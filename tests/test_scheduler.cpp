#include "octoling/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef OCTOLING_SOURCE_DIR
#define OCTOLING_SOURCE_DIR "."  // set by CMake to the repo root
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

using namespace octoling;

// -----------------------------------------------------------------------------
// Pure-CPU Mock ExecutionEngine for Deterministic Scheduler Verification
// -----------------------------------------------------------------------------
class MockExecutionEngine final : public ExecutionEngine {
public:
    struct RecordedStep {
        size_t num_prefills = 0;
        size_t num_decodes = 0;
        uint32_t prefill_tokens_total = 0;
        uint32_t prefill_chunk_cap = 0;
        uint32_t batch_varloop_passes = 3;
        bool varloop_research_mode = false;
        std::vector<uint64_t> prefill_seq_ids;
        std::vector<uint32_t> prefill_start_positions;
        std::vector<bool> prefill_had_images;
        std::vector<std::vector<uint32_t>> prefill_image_offsets;
        std::vector<EnginePrefillItem> prefill_items;
        std::vector<EngineDecodeItem> decode_items;
    };

    // Optional hooks for customizing decode output (DSpark rejection, varloop oscillation)
    std::function<EngineSequenceOutput(const EngineDecodeItem&, const EngineBatchRequest&)>
        custom_decode_fn;
    std::function<TokenId(uint64_t seq_id, uint32_t step_num)> next_token_fn;

    std::mutex mu;
    std::vector<RecordedStep> recorded_steps;
    std::set<uint32_t> currently_pinned_slots;
    std::set<uint32_t> ever_allocated_slots;
    uint32_t max_concurrent_pinned_slots = 0;
    uint32_t max_lockstep_decode_batch = 0;
    std::unordered_map<uint64_t, uint32_t> decode_counts;

    void on_slot_allocated(uint32_t slot_id, uint64_t /*sequence_id*/) override {
        std::lock_guard<std::mutex> lock(mu);
        currently_pinned_slots.insert(slot_id);
        ever_allocated_slots.insert(slot_id);
        max_concurrent_pinned_slots = std::max<uint32_t>(
            max_concurrent_pinned_slots,
            static_cast<uint32_t>(currently_pinned_slots.size()));
    }

    void on_slot_released(uint32_t slot_id, uint64_t /*sequence_id*/) override {
        std::lock_guard<std::mutex> lock(mu);
        currently_pinned_slots.erase(slot_id);
    }

    Result<EngineBatchResult> execute_step(const EngineBatchRequest& batch) override {
        RecordedStep rec;
        rec.num_prefills = batch.prefills.size();
        rec.num_decodes = batch.decodes.size();
        rec.prefill_chunk_cap = batch.prefill_chunk_cap;
        rec.batch_varloop_passes = batch.batch_varloop_passes;
        rec.varloop_research_mode = batch.varloop_research_mode;
        rec.prefill_items = batch.prefills;
        rec.decode_items = batch.decodes;

        EngineBatchResult res;
        res.gpu_duration_ms = 10.0;
        res.wall_duration_ms = 10.0;

        for (const auto& p : batch.prefills) {
            rec.prefill_seq_ids.push_back(p.sequence_id);
            rec.prefill_start_positions.push_back(p.kv_start_pos);
            rec.prefill_had_images.push_back(p.has_image_embeddings);
            rec.prefill_image_offsets.push_back(p.image_token_chunk_offsets);
            rec.prefill_tokens_total += static_cast<uint32_t>(p.tokens.size());
            res.total_prefill_tokens += static_cast<uint32_t>(p.tokens.size());

            EngineSequenceOutput out;
            out.sequence_id = p.sequence_id;
            out.finished_prefill_chunk = true;
            out.effective_varloop_passes = p.varloop_passes;
            if (p.is_final_chunk) {
                const TokenId tok = next_token_fn ? next_token_fn(p.sequence_id, 0) : 100;
                out.emitted_tokens.push_back(tok);
            }
            res.prefill_outputs.push_back(std::move(out));
        }

        for (const auto& d : batch.decodes) {
            uint32_t step_n = 0;
            {
                std::lock_guard<std::mutex> lock(mu);
                step_n = ++decode_counts[d.sequence_id];
            }
            if (custom_decode_fn) {
                EngineSequenceOutput out = custom_decode_fn(d, batch);
                res.total_decode_tokens += static_cast<uint32_t>(out.emitted_tokens.size());
                res.decode_outputs.push_back(std::move(out));
            } else {
                EngineSequenceOutput out;
                out.sequence_id = d.sequence_id;
                out.effective_varloop_passes = d.varloop_passes;
                const TokenId tok = next_token_fn
                    ? next_token_fn(d.sequence_id, step_n)
                    : static_cast<TokenId>(200 + step_n);
                out.emitted_tokens.push_back(tok);
                res.total_decode_tokens += 1;
                res.decode_outputs.push_back(std::move(out));
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu);
            max_lockstep_decode_batch = std::max<uint32_t>(
                max_lockstep_decode_batch,
                static_cast<uint32_t>(batch.decodes.size()));
            recorded_steps.push_back(std::move(rec));
        }

        return res;
    }
};

// -----------------------------------------------------------------------------
// Mock Warm RAM Radix Prefix Cache + Anchor Snapshot Store
// -----------------------------------------------------------------------------
class MockPrefixCache final : public PrefixCacheInterface {
public:
    static constexpr uint32_t kBlockSize = 64;

    std::vector<std::vector<TokenId>> cached_prefixes;
    uint64_t hit_tokens = 0;
    uint64_t miss_tokens = 0;
    uint64_t anchor_hits = 0;
    uint64_t anchor_saves = 0;
    uint64_t async_nvme_triggers = 0;
    uint64_t sync_nvme_flushes = 0;

    RadixLookupResult lookup_and_pin(
        uint64_t /*sequence_id*/,
        uint32_t /*slot_id*/,
        std::span<const TokenId> prompt_tokens,
        PrecisionProfile /*profile*/) override
    {
        RadixLookupResult r;
        uint32_t best = 0;
        for (const auto& entry : cached_prefixes) {
            const size_t lim = std::min(entry.size(), prompt_tokens.size());
            size_t match = 0;
            while (match < lim && entry[match] == prompt_tokens[match]) {
                ++match;
            }
            const uint32_t aligned = static_cast<uint32_t>((match / kBlockSize) * kBlockSize);
            if (aligned > best) {
                best = aligned;
            }
        }
        if (best > 0) {
            r.matched_node_id = 1;
            r.matched_tokens = best;
            r.restored_from_anchor = true;
            r.hit_warm_ram = true;
            r.lookup_ms = 0.25;
            hit_tokens += best;
            ++anchor_hits;
        }
        miss_tokens += (prompt_tokens.size() > best) ? (prompt_tokens.size() - best) : 0;
        return r;
    }

    void insert_and_snapshot(
        uint64_t /*sequence_id*/,
        uint32_t /*slot_id*/,
        std::span<const TokenId> tokens,
        PrecisionProfile /*profile*/) override
    {
        if (tokens.size() >= kBlockSize) {
            cached_prefixes.emplace_back(tokens.begin(), tokens.end());
            ++anchor_saves;
        }
    }

    void release_sequence(uint64_t /*sequence_id*/, uint32_t /*slot_id*/) override {}

    void schedule_async_nvme_snapshot() override { ++async_nvme_triggers; }

    Status flush_nvme_snapshots_sync() override {
        ++sync_nvme_flushes;
        return {};
    }

    RadixCacheStats stats() const override {
        RadixCacheStats s;
        s.hit_tokens = hit_tokens;
        s.miss_tokens = miss_tokens;
        s.used_bytes = cached_prefixes.size() * 1024 * 1024;
        s.capacity_bytes = 48ull * 1024ull * 1024ull * 1024ull;
        s.anchor_snapshot_hits = anchor_hits;
        s.anchor_snapshot_saves = anchor_saves;
        s.nvme_async_flushes = async_nvme_triggers;
        return s;
    }
};

// -----------------------------------------------------------------------------
// Mock 16-Core ANE Vision Encoder (controllable promise for true overlap testing)
// -----------------------------------------------------------------------------
class MockVisionEncoder final : public VisionEncoderInterface {
public:
    std::promise<Result<VisionEncodeResult>> promise;
    std::atomic<uint32_t> dispatch_count{0};

    std::future<Result<VisionEncodeResult>> encode_async(
        uint64_t /*sequence_id*/,
        std::vector<ImagePayload> /*images*/) override
    {
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        return promise.get_future();
    }
};

// -----------------------------------------------------------------------------
// Mock Stateful Grammar Session (for Empty-Intersection Bypass & Rollback tests)
// -----------------------------------------------------------------------------
struct MockGrammarState {
    bool force_empty_top32k_intersection = false;
    std::vector<TokenId> history;
    uint32_t rollback_calls = 0;
    size_t total_rolled_back = 0;
    std::vector<std::thread::id> calling_threads;
};

class MockGrammarSession final : public GrammarSession {
public:
    explicit MockGrammarSession(std::shared_ptr<MockGrammarState> state)
        : state_(std::move(state)) {}

    GrammarMaskResult compute_mask(const Top32kTable* /*top32k*/) const override {
        GrammarMaskResult r;
        r.bitmask.assign(kGrammarBitmaskWords, 0ULL);
        // Allow token 42000 (outside Top-32k when force_empty_top32k_intersection is true)
        const TokenId tok = 42000;
        r.bitmask[static_cast<size_t>(tok) >> 6] |= (1ULL << (static_cast<uint32_t>(tok) & 63u));
        r.allowed_count = 1;
        if (state_->force_empty_top32k_intersection) {
            r.top32k_allowed_count = 0;
            r.bypass_to_full_vocab = true;
        } else {
            r.top32k_allowed_count = 1;
            r.bypass_to_full_vocab = false;
        }
        return r;
    }

    bool accept_token(TokenId id) override {
        state_->calling_threads.push_back(std::this_thread::get_id());
        state_->history.push_back(id);
        return true;
    }

    bool rollback(size_t num_tokens) override {
        state_->calling_threads.push_back(std::this_thread::get_id());
        ++state_->rollback_calls;
        const size_t n = std::min(num_tokens, state_->history.size());
        state_->history.resize(state_->history.size() - n);
        state_->total_rolled_back += n;
        return true;
    }

    size_t step_count() const noexcept override { return state_->history.size(); }
    bool is_terminated() const noexcept override { return false; }

private:
    std::shared_ptr<MockGrammarState> state_;
};

// -----------------------------------------------------------------------------
// Test 1: 16-Agent Phase-Barrier Lockstep Batching & Permanent RAM Slot Pinning
// -----------------------------------------------------------------------------
void test_16_agent_lockstep_batching() {
    auto engine = std::make_shared<MockExecutionEngine>();
    SchedulerConfig cfg;
    cfg.max_batch_size = 16;
    cfg.solo_prefill_chunk_size = 1024;
    cfg.piggyback_chunk_size = 256;

    Scheduler sched(cfg, engine);

    constexpr int kAgents = 16;
    constexpr uint32_t kGenTokens = 6;
    std::vector<uint32_t> emitted_counts(kAgents, 0);
    std::vector<bool> completed(kAgents, false);

    for (int i = 0; i < kAgents; ++i) {
        SchedulerRequest req;
        req.request_id = "agent-" + std::to_string(i);
        req.prompt_tokens = {10, 20, 30, 40, 50, 60, 70, 80}; // 8 tokens each -> all prefill in 1 solo chunk
        req.max_tokens = kGenTokens;
        req.on_token = [i, &emitted_counts, &completed](const ScheduledTokenEvent& ev) {
            if (ev.is_final) {
                completed[i] = (ev.finish_reason == "length");
            } else {
                ++emitted_counts[i];
            }
            return true;
        };
        (void)sched.submit(std::move(req));
    }

    int guard = 0;
    while (sched.step_once() && ++guard < 100) {}

    for (int i = 0; i < kAgents; ++i) {
        CHECK(completed[i]);
        CHECK(emitted_counts[i] == kGenTokens);
    }

    CHECK(engine->max_concurrent_pinned_slots == 16);
    CHECK(engine->currently_pinned_slots.empty());
    CHECK(engine->max_lockstep_decode_batch == 16);

    const auto st = sched.stats();
    CHECK(st.swa_eviction_count == 0);
    CHECK(st.total_requests_completed == 16);
    CHECK(st.pinned_slots_in_use == 0);

    std::cout << "[PASS] test_16_agent_lockstep_batching (max_batch="
              << engine->max_lockstep_decode_batch << ", pinned_slots="
              << engine->max_concurrent_pinned_slots << ", swa_evictions=0)\n";
}

// -----------------------------------------------------------------------------
// Test 2: SRPF Piggybacked Chunked Prefill (C = 256) During 64K Repo Ingestion
// -----------------------------------------------------------------------------
void test_srpf_piggybacked_chunked_prefill() {
    auto engine = std::make_shared<MockExecutionEngine>();
    SchedulerConfig cfg;
    cfg.max_batch_size = 16;
    cfg.piggyback_chunk_size = 256;
    cfg.srpf_max_deferrals = 100; // Observe strict SRPF ordering clearly

    Scheduler sched(cfg, engine);

    // Launch 8 active decoding agents first (short 16-token prompts, long 30-token decode)
    std::vector<uint32_t> decode_agent_tokens(8, 0);
    for (int i = 0; i < 8; ++i) {
        SchedulerRequest req;
        req.request_id = "decoder-" + std::to_string(i);
        req.prompt_tokens.assign(16, static_cast<TokenId>(10 + i));
        req.max_tokens = 30;
        req.on_token = [i, &decode_agent_tokens](const ScheduledTokenEvent& ev) {
            if (!ev.is_final) ++decode_agent_tokens[i];
            return true;
        };
        (void)sched.submit(std::move(req));
    }

    // Step 1 prefills all 8 decoding agents (8 * 16 = 128 <= 1024) -> all 8 now decoding!
    CHECK(sched.step_once());
    CHECK(sched.stats().active_decoding_streams == 8);

    // Inject 64K repo ingestion (65,536 tokens), medium turn (384 tokens), short turn (128 tokens)
    std::vector<std::string> first_token_order;
    auto submit_prefill = [&](const std::string& name, size_t len) {
        SchedulerRequest req;
        req.request_id = name;
        req.prompt_tokens.assign(len, 42);
        req.max_tokens = 2;
        req.on_token = [name, &first_token_order](const ScheduledTokenEvent& ev) {
            if (!ev.is_final && ev.completion_tokens == 1) {
                first_token_order.push_back(name);
            }
            return true;
        };
        (void)sched.submit(std::move(req));
    };

    submit_prefill("repo_64k", 65536);
    submit_prefill("medium_384", 384);
    submit_prefill("short_128", 128);

    // Run 6 piggybacked steps while the 8 decoders are actively streaming
    const size_t step_start = engine->recorded_steps.size();
    for (int s = 0; s < 6; ++s) {
        CHECK(sched.step_once());
    }

    // Verify invariants across all 6 piggybacked steps:
    for (size_t idx = step_start; idx < engine->recorded_steps.size(); ++idx) {
        const auto& rec = engine->recorded_steps[idx];
        // Active decoders NEVER stalled during 64K ingestion!
        CHECK(rec.num_decodes >= 8);
        // Piggybacked prefill chunk strictly capped at C = 256!
        CHECK(rec.prefill_tokens_total <= 256);
    }

    // Verify SRPF completion order: short_128 finished FIRST, medium_384 SECOND,
    // while repo_64k is still smoothly chunking in the background!
    CHECK(first_token_order.size() == 2);
    if (first_token_order.size() >= 2) {
        CHECK(first_token_order[0] == "short_128");
        CHECK(first_token_order[1] == "medium_384");
    }

    // All 8 original decoders streamed on every single step without stalling
    for (int i = 0; i < 8; ++i) {
        CHECK(decode_agent_tokens[i] == 7); // 1 from prefill + 6 decode steps
    }

    std::cout << "[PASS] test_srpf_piggybacked_chunked_prefill (SRPF order="
              << first_token_order[0] << " -> " << first_token_order[1]
              << ", 8 active decoders streamed uninterrupted at C<=256)\n";
}

// -----------------------------------------------------------------------------
// Test 3: Warm RAM Radix Prefix Hit, Anchor Restore & NVMe Snapshot Flush
// -----------------------------------------------------------------------------
void test_radix_prefix_hits_and_nvme_flush() {
    auto engine = std::make_shared<MockExecutionEngine>();
    auto radix = std::make_shared<MockPrefixCache>();
    SchedulerConfig cfg;
    cfg.nvme_snapshot_interval_completions = 2;

    Scheduler sched(cfg, engine, radix);

    std::vector<TokenId> shared_prefix(896);
    for (size_t i = 0; i < shared_prefix.size(); ++i) {
        shared_prefix[i] = static_cast<TokenId>(1000 + (i % 500));
    }

    // Turn 1: cold miss -> inserts prefix + Anchor Snapshot into warm RAM Radix pool
    {
        SchedulerRequest r1;
        r1.prompt_tokens = shared_prefix;
        for (int i = 0; i < 128; ++i) r1.prompt_tokens.push_back(5000 + i);
        r1.max_tokens = 2;
        (void)sched.submit(std::move(r1));
        while (sched.step_once()) {}
    }
    CHECK(radix->anchor_saves >= 1);

    // Turn 2: warm RAM Radix hit on all 896 prefix tokens -> engine only prefills 128 suffix tokens!
    const size_t steps_before_r2 = engine->recorded_steps.size();
    uint32_t observed_radix_hit = 0;
    {
        SchedulerRequest r2;
        r2.prompt_tokens = shared_prefix;
        for (int i = 0; i < 128; ++i) r2.prompt_tokens.push_back(9000 + i);
        r2.max_tokens = 2;
        r2.on_token = [&](const ScheduledTokenEvent& ev) {
            if (ev.is_final) observed_radix_hit = ev.radix_hit_tokens;
            return true;
        };
        (void)sched.submit(std::move(r2));
        while (sched.step_once()) {}
    }

    CHECK(observed_radix_hit == 896);
    CHECK(engine->recorded_steps.size() > steps_before_r2);
    const auto& r2_prefill_step = engine->recorded_steps[steps_before_r2];
    CHECK(r2_prefill_step.prefill_tokens_total == 128);
    CHECK(r2_prefill_step.prefill_start_positions.size() == 1);
    CHECK(r2_prefill_step.prefill_start_positions[0] == 896);

    const auto st = sched.stats();
    CHECK(st.radix_hit_tokens == 896);
    CHECK(st.radix_anchor_restores >= 1);
    CHECK(radix->async_nvme_triggers >= 1);

    auto flush_status = sched.flush_nvme_snapshots();
    CHECK(flush_status.has_value());
    CHECK(radix->sync_nvme_flushes == 1);

    std::cout << "[PASS] test_radix_prefix_hits_and_nvme_flush (hit=" << observed_radix_hit
              << " tok, uncached_prefill=128 tok, anchor_restores=" << st.radix_anchor_restores
              << ")\n";
}

// -----------------------------------------------------------------------------
// Test 4: Concurrent 16-Core ANE ViT Overlap with GPU Text-Prefix Prefill
// -----------------------------------------------------------------------------
void test_ane_vit_overlap_with_text_prefill() {
    auto engine = std::make_shared<MockExecutionEngine>();
    auto vit = std::make_shared<MockVisionEncoder>();
    SchedulerConfig cfg;
    cfg.solo_prefill_chunk_size = 1024;

    Scheduler sched(cfg, engine, nullptr, vit);

    // Construct prompt: 300 text tokens + 4 image tokens (200054) + 50 trailing text tokens
    SchedulerRequest req;
    req.prompt_tokens.assign(300, 77);
    for (int i = 0; i < 4; ++i) {
        req.prompt_tokens.push_back(ModelConfig::image_token_id); // 200054
    }
    for (int i = 0; i < 50; ++i) {
        req.prompt_tokens.push_back(88);
    }
    ImagePayload img;
    img.media_type = "image/png";
    img.data = "iVBORw0KGgo=";
    req.images.push_back(img);
    req.max_tokens = 2;

    bool done = false;
    req.on_token = [&](const ScheduledTokenEvent& ev) {
        if (ev.is_final) done = true;
        return true;
    };
    (void)sched.submit(std::move(req));

    // Step 1 BEFORE ANE finishes: GPU MUST immediately prefill the 300-token text prefix!
    CHECK(sched.step_once());
    CHECK(vit->dispatch_count.load() == 1);
    CHECK(engine->recorded_steps.size() == 1);
    CHECK(engine->recorded_steps[0].prefill_tokens_total == 300);
    CHECK(engine->recorded_steps[0].prefill_had_images[0] == false);
    CHECK(sched.stats().vision_overlapped_text_tokens == 300);

    // Now ANE ViT completes asynchronously with 4 visual embeddings
    VisionEncodeResult vres;
    vres.gpu_embeddings_va = 0xCAFE0000ULL;
    vres.num_visual_tokens = 4;
    vres.bucket_patches = 256;
    vres.ane_duration_ms = 8.5;
    vit->promise.set_value(vres);

    // Next step prefills the remaining 54 tokens (4 image tokens at offsets 0..3 + 50 text tokens)
    CHECK(sched.step_once());
    CHECK(engine->recorded_steps.size() == 2);
    CHECK(engine->recorded_steps[1].prefill_tokens_total == 54);
    CHECK(engine->recorded_steps[1].prefill_had_images[0] == true);
    CHECK(engine->recorded_steps[1].prefill_image_offsets[0] == std::vector<uint32_t>({0, 1, 2, 3}));

    while (sched.step_once()) {}
    CHECK(done);

    std::cout << "[PASS] test_ane_vit_overlap_with_text_prefill (overlapped_text=300 tok, "
                 "image_offsets=[0,1,2,3])\n";
}

// -----------------------------------------------------------------------------
// Test 5: Isolated TML-d24-varloop-research Invariants & rho_osc < 0 Guard
// -----------------------------------------------------------------------------
void test_varloop_invariants_and_oscillation_guard() {
    // 5a. Pure VarloopOscillationGuard math verification
    {
        // Converging sequence (all deltas point in +x direction -> rho_osc = +1.0)
        std::vector<std::vector<float>> converging;
        for (int p = 0; p < 8; ++p) {
            converging.push_back({static_cast<float>(p) * 1.0f, 0.0f, 0.0f, 0.0f});
        }
        auto r_conv = VarloopOscillationGuard::evaluate_pass_hiddens(8, converging);
        CHECK(r_conv.evaluated);
        CHECK(!r_conv.triggered);
        CHECK(r_conv.safe_effective_passes == 8);

        // Oscillating sequence starting at pass 6 (indices 0..4 move +x, index 5 reverses -x -> rho_osc = -1.0)
        std::vector<std::vector<float>> oscillating = {
            {0.0f, 0.0f}, {1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}, {4.0f, 0.0f}, // passes 1..5
            {2.0f, 0.0f}, // pass 6: reverses direction!
            {5.0f, 0.0f}, // pass 7
        };
        auto r_osc = VarloopOscillationGuard::evaluate_pass_hiddens(7, oscillating);
        CHECK(r_osc.evaluated);
        CHECK(r_osc.triggered);
        CHECK(r_osc.trigger_pass == 6);
        CHECK(r_osc.safe_effective_passes == 5);
        CHECK(r_osc.min_rho_osc < 0.0f);

        // Oscillation at N <= 5 MUST NOT trigger guard (guard is strictly above N = 5)
        std::vector<std::vector<float>> low_n_osc = {
            {0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f},
        };
        auto r_low = VarloopOscillationGuard::evaluate_pass_hiddens(5, low_n_osc);
        CHECK(!r_low.evaluated);
        CHECK(!r_low.triggered);
        CHECK(r_low.safe_effective_passes == 5);
    }

    // 5b. Normal scheduler: N == 3 enables DSpark; N != 3 forces DSpark OFF & lazy backfill OFF
    {
        auto engine = std::make_shared<MockExecutionEngine>();
        SchedulerConfig cfg;
        cfg.enable_dspark = true;
        cfg.varloop.research_profile_enabled = false;

        Scheduler sched(cfg, engine);

        SchedulerRequest req_n3;
        req_n3.prompt_tokens = {1, 2, 3, 4};
        req_n3.max_tokens = 2;
        req_n3.varloop_passes = 3;
        (void)sched.submit(std::move(req_n3));
        while (sched.step_once()) {}

        bool saw_n3_dspark = false;
        for (const auto& step : engine->recorded_steps) {
            for (const auto& d : step.decode_items) {
                if (d.varloop_passes == 3) {
                    CHECK(d.use_dspark == true);
                    CHECK(d.max_draft_tokens > 0);
                    CHECK(d.allow_lazy_backfill == true);
                    saw_n3_dspark = true;
                }
            }
        }
        CHECK(saw_n3_dspark);

        // Now submit N = 6 (N != 3) -> MUST force DSpark OFF & lazy backfill OFF!
        engine->recorded_steps.clear();
        SchedulerRequest req_n6;
        req_n6.prompt_tokens = {1, 2, 3, 4};
        req_n6.max_tokens = 2;
        req_n6.varloop_passes = 6;
        (void)sched.submit(std::move(req_n6));
        while (sched.step_once()) {}

        bool saw_n6_decode = false;
        for (const auto& step : engine->recorded_steps) {
            for (const auto& d : step.decode_items) {
                CHECK(d.varloop_passes == 6);
                CHECK(d.use_dspark == false);
                CHECK(d.max_draft_tokens == 0);
                CHECK(d.allow_lazy_backfill == false);
                saw_n6_decode = true;
            }
        }
        CHECK(saw_n6_decode);
        CHECK(sched.stats().varloop_dspark_suppressions >= 1);
    }

    // 5c. Isolated TML-d24-varloop-research profile:
    //     - Forces DSpark OFF, Batched Lazy Backfill OFF, NO reasoning_effort compression EVEN at N=3
    //     - Turn-boundary N in [1..10] validation
    //     - Runtime rho_osc < 0 guard clamps oscillating N = 8 down to safe N = 6 on subsequent steps!
    {
        auto engine = std::make_shared<MockExecutionEngine>();
        std::vector<uint32_t> observed_decode_passes;
        engine->custom_decode_fn = [&](const EngineDecodeItem& d, const EngineBatchRequest& batch) {
            CHECK(batch.varloop_research_mode == true);
            CHECK(d.use_dspark == false);
            CHECK(d.max_draft_tokens == 0);
            CHECK(d.allow_lazy_backfill == false);
            observed_decode_passes.push_back(d.varloop_passes);

            EngineSequenceOutput out;
            out.sequence_id = d.sequence_id;
            out.emitted_tokens = {300};
            out.effective_varloop_passes = d.varloop_passes;
            if (d.varloop_passes > 5) {
                CHECK(batch.capture_pass_hiddens == true);
                // Pass 1..6 monotonic, pass 7 reverses direction (rho_osc = -1.0 < 0 -> safe N = 6)
                out.pass_hiddens = {
                    {0.0f, 0.0f}, {1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f},
                    {4.0f, 0.0f}, {5.0f, 0.0f}, {2.0f, 0.0f}, {6.0f, 0.0f},
                };
            }
            return out;
        };

        SchedulerConfig cfg;
        cfg.enable_dspark = true; // Explicitly requested, MUST be overridden by research profile!
        cfg.varloop.research_profile_enabled = true;
        cfg.varloop.default_passes = 3;

        CHECK(!cfg.varloop.dspark_allowed(3));
        CHECK(!cfg.varloop.lazy_backfill_allowed(3));
        CHECK(!cfg.varloop.reasoning_effort_compression_allowed(3));

        Scheduler sched(cfg, engine);
        CHECK(!sched.set_turn_varloop_passes(0).has_value());
        CHECK(!sched.set_turn_varloop_passes(11).has_value());
        CHECK(sched.set_turn_varloop_passes(8).has_value());
        CHECK(sched.turn_varloop_passes() == 8);

        SchedulerRequest req;
        req.prompt_tokens = {10, 20, 30, 40};
        req.max_tokens = 4; // 1 from prefill + 3 decode steps
        (void)sched.submit(std::move(req));
        while (sched.step_once()) {}

        // First decode step runs at N = 8, triggers rho_osc < 0 at pass 7 -> clamps to N = 6 for steps 2 & 3!
        CHECK(observed_decode_passes.size() == 3);
        if (observed_decode_passes.size() == 3) {
            CHECK(observed_decode_passes[0] == 8);
            CHECK(observed_decode_passes[1] == 6);
            CHECK(observed_decode_passes[2] == 6);
        }
        CHECK(sched.stats().varloop_oscillation_guards_triggered == 1);
    }

    std::cout << "[PASS] test_varloop_invariants_and_oscillation_guard\n";
}

// -----------------------------------------------------------------------------
// Test 6: Super-Core #1 Grammar FSM Overlap, Top-32k Bypass & DSpark Rollback
// -----------------------------------------------------------------------------
void test_grammar_supercore_bypass_and_rollback() {
    auto engine = std::make_shared<MockExecutionEngine>();
    auto grammar_state = std::make_shared<MockGrammarState>();
    grammar_state->force_empty_top32k_intersection = true;
    auto grammar_ptr = std::make_unique<MockGrammarSession>(grammar_state);

    const std::thread::id main_tid = std::this_thread::get_id();
    bool saw_bypass_flag = false;
    bool saw_tree_disabled = false;

    engine->custom_decode_fn = [&](const EngineDecodeItem& d, const EngineBatchRequest& batch) {
        CHECK(d.grammar_constrained);
        CHECK(d.use_dspark);
        saw_bypass_flag = d.grammar_bypass_to_full_201k;
        saw_tree_disabled = !d.allow_draft_tree;
        CHECK(batch.grammar_step_fn != nullptr);

        // Simulate DSpark drafting K = 4 speculative tokens [501, 502, 503, 504],
        // invoking Super Core #1 grammar_step_fn on each step
        const std::vector<TokenId> drafted = {501, 502, 503, 504};
        for (uint32_t k = 0; k < drafted.size(); ++k) {
            const TokenId prev = (k == 0) ? d.input_token : drafted[k - 1];
            auto m = batch.grammar_step_fn(d.sequence_id, k, prev);
            CHECK(m.bypass_to_full_vocab);
            CHECK(m.allowed_count > 0);
        }
        // Step k=4 pushes the 4th drafted token (504) onto grammar rollback stack
        (void)batch.grammar_step_fn(d.sequence_id, 4, drafted[3]);

        // Target verify accepts ONLY drafted[0] (501), rejects [502, 503, 504] (3 tokens!),
        // and emits correction token 777
        EngineSequenceOutput out;
        out.sequence_id = d.sequence_id;
        out.drafted_tokens = drafted;
        out.drafted_count = 4;
        out.accepted_draft_count = 1;
        out.emitted_tokens = {501, 777};
        return out;
    };

    SchedulerConfig cfg;
    cfg.enable_dspark = true;
    cfg.dspark_gamma = 4;

    Scheduler sched(cfg, engine);

    SchedulerRequest req;
    req.prompt_tokens = {1, 2, 3, 4};
    req.max_tokens = 3; // 1 from prefill + 2 verified from 1 DSpark decode step
    req.grammar_session = std::move(grammar_ptr);

    std::vector<TokenId> received;
    req.on_token = [&](const ScheduledTokenEvent& ev) {
        if (!ev.is_final) received.push_back(ev.token_id);
        return true;
    };
    (void)sched.submit(std::move(req));

    // Step 1: prefill emits first token (100) — verify step-0 grammar mask & bypass were attached!
    CHECK(sched.step_once());
    CHECK(!engine->recorded_steps.empty());
    CHECK(engine->recorded_steps[0].prefill_items.size() == 1);
    CHECK(engine->recorded_steps[0].prefill_items[0].grammar_constrained);
    CHECK(engine->recorded_steps[0].prefill_items[0].grammar_mask != nullptr);
    CHECK(engine->recorded_steps[0].prefill_items[0].grammar_bypass_to_full_201k);
    // Step 2: DSpark decode drafts 4, accepts 1 + correction 777 -> rolls back 3 rejected tokens!
    CHECK(sched.step_once());

    CHECK(saw_bypass_flag);
    CHECK(saw_tree_disabled);
    CHECK(received == std::vector<TokenId>({100, 501, 777}));
    CHECK(grammar_state->rollback_calls == 1);
    CHECK(grammar_state->total_rolled_back == 3);
    CHECK(grammar_state->history == std::vector<TokenId>({100, 501, 777}));

    // Verify grammar operations executed off the main thread (on Super Core #1 GrammarWorker!)
    bool ran_on_worker_thread = false;
    for (auto tid : grammar_state->calling_threads) {
        if (tid != main_tid) ran_on_worker_thread = true;
    }
    CHECK(ran_on_worker_thread);

    const auto st = sched.stats();
    CHECK(st.grammar_bypass_count >= 1);
    CHECK(st.grammar_rollbacks == 1);
    CHECK(st.grammar_rolled_back_tokens == 3);
    CHECK(st.dspark_drafted_tokens == 4);
    CHECK(st.dspark_accepted_tokens == 1);

    std::cout << "[PASS] test_grammar_supercore_bypass_and_rollback (bypasses="
              << st.grammar_bypass_count << ", rollbacks=" << st.grammar_rollbacks
              << ", rolled_back_tokens=" << st.grammar_rolled_back_tokens << ")\n";
}

// -----------------------------------------------------------------------------
// Test 7: InferenceBackend Bridge (SchedulerBackend) + Background Thread + Stop
// -----------------------------------------------------------------------------
void test_scheduler_backend_adapter() {
    auto engine = std::make_shared<MockExecutionEngine>();
    // Emit thinking channel, then text channel, then EOS
    const std::vector<TokenId> script = {
        special_tokens::kContentThinking,
        10, // "think"
        special_tokens::kEndMessage,
        special_tokens::kContentText,
        11, // "hello"
        12, // " world"
        ModelConfig::eos_token_id,
    };
    engine->next_token_fn = [&](uint64_t /*seq*/, uint32_t idx) -> TokenId {
        if (idx < script.size()) return script[idx];
        return ModelConfig::eos_token_id;
    };

    SchedulerConfig cfg;
    auto sched = std::make_shared<Scheduler>(cfg, engine);
    sched->start();

    auto decoder = [](TokenId id) -> std::string {
        if (id == 10) return "think";
        if (id == 11) return "hello";
        if (id == 12) return " world";
        return "";
    };
    SchedulerBackend backend(sched, nullptr, decoder);

    auto models = backend.list_models();
    CHECK(models.size() == 1);
    CHECK(models[0].supports_varloop);
    CHECK(backend.get_health().healthy);

    GenerationRequest greq;
    greq.request_id = "req-backend-1";
    greq.prompt_tokens = {1, 2, 3, 4};
    greq.max_tokens = 32;

    std::string reasoning_acc;
    std::string text_acc;
    std::string finish_reason;
    backend.generate(greq, [&](const StreamChunk& chunk) {
        reasoning_acc += chunk.reasoning_text;
        text_acc += chunk.text;
        if (chunk.is_final) {
            finish_reason = chunk.finish_reason;
        }
        return true;
    });

    CHECK(reasoning_acc == "think");
    CHECK(text_acc == "hello world");
    CHECK(finish_reason == "stop");

    auto metrics = backend.get_metrics();
    CHECK(metrics.total_requests >= 1);
    CHECK(metrics.total_completion_tokens >= 6);

    sched->stop();

    std::cout << "[PASS] test_scheduler_backend_adapter (reasoning=\"" << reasoning_acc
              << "\", text=\"" << text_acc << "\", finish=" << finish_reason << ")\n";
}

#if defined(OCTOLING_HAS_FRONTEND)
class CaptureHttpWriter final : public HttpStreamWriter {
public:
    uint32_t status = 0;
    std::string content_type;
    std::string body;
    std::vector<std::string> sse_chunks;

    void send_response(uint32_t status_code, std::string_view ct, std::string_view b) override {
        status = status_code;
        content_type = std::string(ct);
        body = std::string(b);
    }

    bool begin_sse(uint32_t status_code) override {
        status = status_code;
        content_type = "text/event-stream";
        return true;
    }

    bool write_sse_chunk(std::string_view data) override {
        sse_chunks.emplace_back(data);
        return true;
    }

    void finish_sse() override {}
};

void test_frontend_http_and_real_grammar_integration() {
    auto engine = std::make_shared<MockExecutionEngine>();
    engine->next_token_fn = [](uint64_t /*seq*/, uint32_t step) -> TokenId {
        if (step == 0) return 10;
        if (step == 1) return 11;
        return ModelConfig::eos_token_id;
    };

    // Load real model tokenizer if accessible (optional in case test runs without model/)
    std::shared_ptr<const Tokenizer> tokenizer;
    std::shared_ptr<const VocabGrammarIndex> gidx;
    std::optional<Top32kTable> top32k;
    if (std::filesystem::exists(OCTOLING_SOURCE_DIR "/model/tiktoken/tokenizer.model")) {
        auto tres = Tokenizer::load(OCTOLING_SOURCE_DIR "/model");
        if (tres.has_value()) {
            tokenizer = std::make_shared<Tokenizer>(std::move(*tres));
            top32k = tokenizer->build_top32k_table();
            auto gres = VocabGrammarIndex::build(*tokenizer);
            if (gres.has_value()) {
                gidx = std::move(*gres);
            }
        }
    }

    SchedulerConfig cfg;
    cfg.enable_dspark = true;
    auto sched = std::make_shared<Scheduler>(
        cfg, engine, nullptr, nullptr, nullptr, top32k ? &*top32k : nullptr);
    sched->start();

    // 1. Test real HttpRouter -> SchedulerBackend -> Scheduler endpoints
    auto backend = std::make_shared<SchedulerBackend>(sched, tokenizer, [](TokenId id) {
        return id == 10 ? std::string("Hi") : std::string("!");
    });
    HttpRouter router(backend, tokenizer, gidx);

    {
        HttpRequest req;
        req.method = "GET";
        req.target = "/health";
        CaptureHttpWriter w;
        router.handle(req, w);
        CHECK(w.status == 200);
        CHECK(w.body.find("\"ok\"") != std::string::npos);
    }

    {
        HttpRequest req;
        req.method = "GET";
        req.target = "/v1/models";
        CaptureHttpWriter w;
        router.handle(req, w);
        CHECK(w.status == 200);
        CHECK(w.body.find("inkling-2-mini") != std::string::npos);
    }

    {
        HttpRequest req;
        req.method = "POST";
        req.target = "/v1/chat/completions";
        req.body = R"({"model":"inkling-2-mini","messages":[{"role":"user","content":"Hello"}],"max_tokens":8,"stream":true})";
        CaptureHttpWriter w;
        router.handle(req, w);
        CHECK(w.status == 200);
        CHECK(!w.sse_chunks.empty());
    }

    {
        HttpRequest req;
        req.method = "POST";
        req.target = "/v1/messages";
        req.body = R"({"model":"inkling-2-mini","max_tokens":8,"messages":[{"role":"user","content":"Hello"}]})";
        CaptureHttpWriter w;
        router.handle(req, w);
        CHECK(w.status == 200);
        CHECK(w.body.find("\"content\"") != std::string::npos);
    }

    sched->stop();

    // 2. Test REAL CompiledGrammar + GrammarMatcher Empty-Intersection Guard on Super Core #1
    if (gidx && top32k) {
        // Find a valid BPE token strictly OUTSIDE Top-32k
        TokenId rare_token = -1;
        for (TokenId id = static_cast<TokenId>(ModelConfig::real_bpe_vocab_size) - 1; id >= 0; --id) {
            if (!top32k->contains(id)) {
                rare_token = id;
                break;
            }
        }
        CHECK(rare_token >= 0);

        std::array<TokenId, 1> whitelist = {rare_token};
        auto compiled = CompiledGrammar::from_token_whitelist(gidx, whitelist, /*repeat=*/false, {});
        CHECK(compiled.has_value());

        auto g_engine = std::make_shared<MockExecutionEngine>();
        bool saw_real_bypass = false;
        g_engine->custom_decode_fn = [&](const EngineDecodeItem& d, const EngineBatchRequest&) {
            saw_real_bypass = d.grammar_bypass_to_full_201k;
            CHECK(d.grammar_constrained);
            CHECK(!d.allow_draft_tree);
            EngineSequenceOutput out;
            out.sequence_id = d.sequence_id;
            out.emitted_tokens = {rare_token};
            return out;
        };

        SchedulerConfig gcfg;
        gcfg.enable_dspark = true;
        Scheduler gsched(gcfg, g_engine, nullptr, nullptr, nullptr, &*top32k);

        SchedulerRequest greq;
        greq.prompt_tokens = {1, 2, 3, 4};
        greq.max_tokens = 2;
        greq.compiled_grammar = *compiled;
        (void)gsched.submit(std::move(greq));
        CHECK(gsched.step_once()); // prefill
        CHECK(gsched.step_once()); // decode with REAL GrammarMatcher on Super Core #1

        CHECK(saw_real_bypass);
        CHECK(gsched.stats().grammar_bypass_count >= 1);
    }

    std::cout << "[PASS] test_frontend_http_and_real_grammar_integration\n";
}
#endif

// -----------------------------------------------------------------------------
// Test 9: Verifier Regression Suite
//   - submit() seq_id matches engine prefill/decode sequence_id identically
//   - Re-entrant sched.stats() inside on_token callback (proves unlocked callbacks)
//   - Fair round-robin across mixed varloop N=3 and N=7 groups (zero starvation)
//   - SchedulerBackend preserves turn-boundary varloop N, extracts tool_calls args
//     with finish_reason="tool_calls", and holds back cross-token / mid-token stop seqs
// -----------------------------------------------------------------------------
void test_verifier_regressions() {
    // 9a. seq_id consistency + re-entrant stats() inside on_token + mixed N round-robin
    {
        auto engine = std::make_shared<MockExecutionEngine>();
        SchedulerConfig cfg;
        cfg.max_batch_size = 16;
        Scheduler sched(cfg, engine);

        uint32_t cb_stats_reads = 0;
        SchedulerRequest r3;
        r3.prompt_tokens = {1, 2, 3, 4};
        r3.max_tokens = 4;
        r3.varloop_passes = 3;
        r3.on_token = [&](const ScheduledTokenEvent&) {
            // Re-entrant call into Scheduler::stats() MUST NOT deadlock!
            (void)sched.stats();
            ++cb_stats_reads;
            return true;
        };
        const uint64_t id3 = sched.submit(std::move(r3));

        SchedulerRequest r7;
        r7.prompt_tokens = {5, 6, 7, 8};
        r7.max_tokens = 4;
        r7.varloop_passes = 7;
        const uint64_t id7 = sched.submit(std::move(r7));

        std::vector<uint32_t> served_ns;
        while (sched.step_once()) {
            served_ns.push_back(engine->recorded_steps.back().batch_varloop_passes);
        }

        // Verify submit() seq_id matched engine sequence_id identically
        bool saw_id3 = false;
        bool saw_id7 = false;
        for (const auto& step : engine->recorded_steps) {
            for (uint64_t sid : step.prefill_seq_ids) {
                if (sid == id3) saw_id3 = true;
                if (sid == id7) saw_id7 = true;
            }
            for (const auto& d : step.decode_items) {
                if (d.sequence_id == id3) saw_id3 = true;
                if (d.sequence_id == id7) saw_id7 = true;
            }
        }
        CHECK(saw_id3);
        CHECK(saw_id7);
        CHECK(cb_stats_reads >= 4);

        // Verify round-robin interleaving: N=3 and N=7 alternate (neither starved until the other finishes)
        bool alternated = false;
        for (size_t i = 1; i < served_ns.size(); ++i) {
            if (served_ns[i] != served_ns[i - 1]) {
                alternated = true;
                break;
            }
        }
        CHECK(alternated);
    }

    // 9b. SchedulerBackend: turn-boundary varloop N preservation + tool_calls + stop-seq holdback
    {
        auto engine = std::make_shared<MockExecutionEngine>();
        uint32_t observed_n = 0;
        const std::vector<TokenId> tool_script = {
            special_tokens::kContentInvokeToolJson,
            10, // "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}"
            special_tokens::kEndMessage,
            ModelConfig::eos_token_id,
        };
        engine->custom_decode_fn = [&](const EngineDecodeItem& d, const EngineBatchRequest&) {
            observed_n = d.varloop_passes;
            EngineSequenceOutput out;
            out.sequence_id = d.sequence_id;
            const uint32_t idx = engine->decode_counts[d.sequence_id];
            out.emitted_tokens = {(idx < tool_script.size()) ? tool_script[idx] : ModelConfig::eos_token_id};
            return out;
        };
        engine->next_token_fn = [&](uint64_t, uint32_t) -> TokenId { return tool_script[0]; };

        SchedulerConfig cfg;
        cfg.varloop.research_profile_enabled = true;
        cfg.varloop.default_passes = 7;
        auto sched = std::make_shared<Scheduler>(cfg, engine);
        sched->start();

        auto dec = [](TokenId id) -> std::string {
            if (id == 10) return R"({"name":"get_weather","args":{"city":"Oslo"}})";
            return "";
        };
        SchedulerBackend backend(sched, nullptr, dec);

        GenerationRequest greq;
        greq.prompt_tokens = {1, 2, 3, 4};
        greq.max_tokens = 16;
        // Leave default greq.varloop_passes (3) -> MUST inherit daemon's turn_varloop_passes (7)!
        std::string finish;
        std::optional<ToolCall> tc;
        backend.generate(greq, [&](const StreamChunk& ch) {
            if (ch.tool_call.has_value()) tc = ch.tool_call;
            if (ch.is_final) finish = ch.finish_reason;
            return true;
        });

        CHECK(observed_n == 7);
        CHECK(finish == "tool_calls");
        CHECK(tc.has_value());
        if (tc.has_value()) {
            CHECK(tc->name == "get_weather");
            CHECK(tc->arguments_json == R"({"city":"Oslo"})");
        }
        sched->stop();
    }

    // 9c. Leak-free cross-token & mid-token stop-sequence holdback buffer
    {
        auto engine = std::make_shared<MockExecutionEngine>();
        // Emits: "hel", "lo ", "ST", "OP", "extra" (cross-token stop "STOP")
        const std::vector<TokenId> seq_tokens = {1, 2, 3, 4, 5, ModelConfig::eos_token_id};
        engine->next_token_fn = [&](uint64_t, uint32_t step) -> TokenId {
            return (step < seq_tokens.size()) ? seq_tokens[step] : ModelConfig::eos_token_id;
        };
        auto sched = std::make_shared<Scheduler>(SchedulerConfig{}, engine);
        sched->start();
        auto dec = [](TokenId id) -> std::string {
            switch (id) {
                case 1: return "hel";
                case 2: return "lo ";
                case 3: return "ST";
                case 4: return "OP_tail";
                case 5: return "extra";
                default: return "";
            }
        };
        SchedulerBackend backend(sched, nullptr, dec);

        GenerationRequest greq;
        greq.prompt_tokens = {10, 20};
        greq.max_tokens = 16;
        greq.stop_sequences = {"STOP"};

        std::string out_text;
        std::string finish;
        backend.generate(greq, [&](const StreamChunk& ch) {
            out_text += ch.text;
            if (ch.is_final) finish = ch.finish_reason;
            return true;
        });

        CHECK(out_text == "hello "); // Zero "ST" prefix leaked, mid-token "OP_tail" stripped!
        CHECK(finish == "stop");
        sched->stop();
    }

    std::cout << "[PASS] test_verifier_regressions\n";
}

} // namespace

int main() {
    test_16_agent_lockstep_batching();
    test_srpf_piggybacked_chunked_prefill();
    test_radix_prefix_hits_and_nvme_flush();
    test_ane_vit_overlap_with_text_prefill();
    test_varloop_invariants_and_oscillation_guard();
    test_grammar_supercore_bypass_and_rollback();
    test_scheduler_backend_adapter();
#if defined(OCTOLING_HAS_FRONTEND)
    test_frontend_http_and_real_grammar_integration();
#endif
    test_verifier_regressions();

    if (g_failures > 0) {
        std::cerr << "test_scheduler FAILED with " << g_failures << " errors.\n";
        return 1;
    }
    std::cout << "ALL test_scheduler checks PASSED!\n";
    return 0;
}
