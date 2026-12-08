#pragma once

#include "octoling/grammar.hpp"
#include "octoling/metal4_hal.hpp"
#include "octoling/server.hpp"
#include "octoling/thermal_cruise.hpp"
#include "octoling/tokenizer.hpp"
#include "octoling/types.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace octoling {

// -----------------------------------------------------------------------------
// Isolated TML-d24-varloop-research Profile & rho_osc < 0 Oscillation Guard
// -----------------------------------------------------------------------------
struct VarloopPolicy {
    static constexpr uint32_t kMinPasses = 1;
    static constexpr uint32_t kMaxPasses = 10;
    static constexpr uint32_t kDefaultPasses = ModelConfig::default_loop_passes; // 3
    static constexpr uint32_t kOscillationGuardStartPass = 5;

    // Enables isolated TML-d24-varloop-research mode:
    //   - DSpark = OFF (hard invariant)
    //   - Batched Lazy Backfill = OFF (hard invariant)
    //   - NO runtime reasoning_effort compression on long system prompts (hard invariant)
    bool research_profile_enabled = false;
    uint32_t default_passes = kDefaultPasses; // Turn-boundary configurable N in [1..10]
    uint32_t oscillation_guard_min_pass = kOscillationGuardStartPass;
    float oscillation_threshold = 0.0f;       // Trigger when rho_osc < 0.0f above N = 5

    [[nodiscard]] static constexpr uint32_t clamp_passes(uint32_t n) noexcept {
        if (n < kMinPasses) return kMinPasses;
        if (n > kMaxPasses) return kMaxPasses;
        return n;
    }

    // Pillar 3 & Pillar 5 hard invariants:
    [[nodiscard]] constexpr bool dspark_allowed(uint32_t active_passes) const noexcept {
        return !research_profile_enabled && active_passes == kDefaultPasses;
    }

    [[nodiscard]] constexpr bool lazy_backfill_allowed(uint32_t active_passes) const noexcept {
        return !research_profile_enabled && active_passes == kDefaultPasses;
    }

    [[nodiscard]] constexpr bool reasoning_effort_compression_allowed(
        uint32_t active_passes) const noexcept
    {
        return !research_profile_enabled && active_passes == kDefaultPasses;
    }
};

struct OscillationCheckResult {
    bool evaluated = false;             // True iff requested_passes > oscillation_guard_min_pass
    bool triggered = false;             // True iff rho_osc < threshold on some pass > 5
    uint32_t trigger_pass = 0;          // 1-based pass index (6..10) that triggered the guard
    uint32_t safe_effective_passes = 3; // Clamped safe loop count (<= trigger_pass - 1, >= 5)
    float min_rho_osc = 1.0f;
    std::vector<float> pass_rho_osc;
};

class VarloopOscillationGuard {
public:
    // Computes consecutive loop hidden-state displacement cosine:
    //   Delta_curr = h_curr - h_prev1
    //   Delta_prev = h_prev1 - h_prev2
    //   rho_osc    = dot(Delta_curr, Delta_prev) / (||Delta_curr|| * ||Delta_prev||)
    // Negative rho_osc (< 0) indicates non-converging direction-reversing oscillation.
    [[nodiscard]] static float compute_delta_cosine(
        std::span<const float> h_prev2,
        std::span<const float> h_prev1,
        std::span<const float> h_curr) noexcept;

    // Evaluates consecutive core-pass hidden states [h_pass1, ..., h_passN].
    // Guard activates strictly above guard_start_pass (default N = 5).
    [[nodiscard]] static OscillationCheckResult evaluate_pass_hiddens(
        uint32_t requested_passes,
        std::span<const std::vector<float>> pass_hiddens,
        uint32_t guard_start_pass = VarloopPolicy::kOscillationGuardStartPass,
        float threshold = 0.0f);

    // Evaluates precomputed per-pass rho_osc values (indexed from 1-based pass 3 onward,
    // or aligned 1:1 with pass index when size == requested_passes).
    [[nodiscard]] static OscillationCheckResult evaluate_pass_cosines(
        uint32_t requested_passes,
        std::span<const float> pass_delta_cosines,
        uint32_t guard_start_pass = VarloopPolicy::kOscillationGuardStartPass,
        float threshold = 0.0f);
};

// -----------------------------------------------------------------------------
// Abstract Grammar Session (Runs on Super Core #1, Wraps GrammarMatcher or Mock)
// -----------------------------------------------------------------------------
class GrammarSession {
public:
    virtual ~GrammarSession() = default;

    [[nodiscard]] virtual GrammarMaskResult compute_mask(const Top32kTable* top32k) const = 0;
    [[nodiscard]] virtual bool accept_token(TokenId id) = 0;
    [[nodiscard]] virtual bool rollback(size_t num_tokens) = 0;
    [[nodiscard]] virtual size_t step_count() const noexcept = 0;
    [[nodiscard]] virtual bool is_terminated() const noexcept = 0;
};

// Factory wrapping real octoling::GrammarMatcher when linked with octoling_frontend.
[[nodiscard]] std::unique_ptr<GrammarSession> make_grammar_session(
    std::shared_ptr<const CompiledGrammar> compiled_grammar);

// -----------------------------------------------------------------------------
// Warm RAM Radix Prefix Pool + Anchor Snapshot Interface (Wraps RadixPool)
// -----------------------------------------------------------------------------
struct RadixLookupResult {
    uint64_t matched_node_id = 0;
    uint32_t matched_tokens = 0;       // Multiple of 64-token radix block size
    bool restored_from_anchor = false; // True when 40x SWA + 192x SConv + AttnRes anchor restored
    bool hit_warm_ram = false;
    bool loaded_from_nvme = false;
    double lookup_ms = 0.0;
};

struct RadixCacheStats {
    uint64_t hit_tokens = 0;
    uint64_t miss_tokens = 0;
    uint64_t used_bytes = 0;
    uint64_t capacity_bytes = 0;
    uint64_t anchor_snapshot_hits = 0;
    uint64_t anchor_snapshot_saves = 0;
    uint64_t nvme_async_flushes = 0;
};

class PrefixCacheInterface {
public:
    virtual ~PrefixCacheInterface() = default;

    [[nodiscard]] virtual RadixLookupResult lookup_and_pin(
        uint64_t sequence_id,
        uint32_t slot_id,
        std::span<const TokenId> prompt_tokens,
        PrecisionProfile profile) = 0;

    virtual void insert_and_snapshot(
        uint64_t sequence_id,
        uint32_t slot_id,
        std::span<const TokenId> tokens,
        PrecisionProfile profile) = 0;

    virtual void release_sequence(uint64_t sequence_id, uint32_t slot_id) = 0;

    // Non-blocking background persistence trigger for cold-reboot NVMe snapshots.
    virtual void schedule_async_nvme_snapshot() {}

    // Synchronous flush invoked during graceful SIGINT daemon shutdown.
    [[nodiscard]] virtual Status flush_nvme_snapshots_sync() { return {}; }

    [[nodiscard]] virtual RadixCacheStats stats() const = 0;
};

// -----------------------------------------------------------------------------
// Concurrent 16-Core ANE ViT Interface (Wraps AneVit / IOSurface Zero-Copy)
// -----------------------------------------------------------------------------
struct VisionEncodeResult {
    GPUAddress gpu_embeddings_va = 0; // Zero-copy IOSurface / BF16 Metal GPU VA
    std::vector<float> host_embeddings; // Optional CPU fallback / test payload [num_tokens * 2304]
    uint32_t num_visual_tokens = 0;
    uint32_t hidden_size = VisionConfig::text_hidden_size; // 2304
    uint32_t bucket_patches = 256; // Selected static bucket in {256, 1024, 2048, 4096}
    double ane_duration_ms = 0.0;
    // RAII keepalive holding underlying MetalBuffer / ResidencySet registration alive
    // until GPU prefill finishes consuming gpu_embeddings_va.
    std::shared_ptr<void> gpu_resource_keepalive;
};

class VisionEncoderInterface {
public:
    virtual ~VisionEncoderInterface() = default;

    // Launches 16-core ANE ViT asynchronously so GPU prefills text prefix concurrently.
    [[nodiscard]] virtual std::future<Result<VisionEncodeResult>> encode_async(
        uint64_t sequence_id,
        std::vector<ImagePayload> images) = 0;
};

// -----------------------------------------------------------------------------
// Mockable ExecutionEngine Interface (Bridges Scheduler -> TargetGraph + DSpark)
// -----------------------------------------------------------------------------
struct EnginePrefillItem {
    uint64_t sequence_id = 0;
    uint32_t slot_id = 0; // Permanently pinned 40x SWA + 192x SConv RAM slot
    uint32_t kv_start_pos = 0;
    uint32_t radix_prefix_len = 0;
    std::vector<TokenId> tokens;
    uint32_t varloop_passes = ModelConfig::default_loop_passes;
    bool is_final_chunk = false;
    bool allow_lazy_backfill = true; // Strictly false when varloop_research or N != 3

    // Multimodal splice metadata (non-empty when chunk covers <|unused_200054|> tokens)
    bool has_image_embeddings = false;
    std::vector<uint32_t> image_token_chunk_offsets;
    std::shared_ptr<const VisionEncodeResult> vision_embeddings;

    // Optional step-0 grammar mask computed on Super Core #1 when is_final_chunk == true
    bool grammar_constrained = false;
    bool grammar_bypass_to_full_201k = false;
    uint64_t grammar_ready_event_value = 0;
    std::shared_ptr<const GrammarMaskResult> grammar_mask;

    // Sampling controls for first token emitted on is_final_chunk == true
    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t rng_seed = 0;
};

struct EngineDecodeItem {
    uint64_t sequence_id = 0;
    uint32_t slot_id = 0; // Permanently pinned 40x SWA + 192x SConv RAM slot
    uint32_t kv_pos = 0;
    uint32_t radix_prefix_len = 0;
    TokenId input_token = ModelConfig::pad_token_id;
    uint32_t varloop_passes = ModelConfig::default_loop_passes;

    // Pillar 3 / Pillar 5 invariants enforced by Scheduler before calling execute_step:
    bool use_dspark = false;             // STRICTLY false when N != 3 or varloop_research_mode
    uint32_t max_draft_tokens = 0;       // Ragged gamma in [4..6] when DSpark active, else 0
    bool allow_lazy_backfill = true;     // STRICTLY false when N != 3 or varloop_research_mode
    bool grammar_constrained = false;
    bool grammar_bypass_to_full_201k = false; // Empty-Intersection Guard
    bool allow_draft_tree = true;        // Strictly false when grammar_constrained
    uint64_t grammar_ready_event_value = 0;
    std::shared_ptr<const GrammarMaskResult> grammar_mask;

    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t rng_seed = 0;
};

// Super Core #1 callback invoked by DSpark draft loop between speculative steps k = 0..K-1.
using GrammarStepCallback = std::function<GrammarMaskResult(
    uint64_t sequence_id,
    uint32_t draft_step_k,
    TokenId prev_draft_token)>;

struct EngineBatchRequest {
    std::vector<EnginePrefillItem> prefills;
    std::vector<EngineDecodeItem> decodes;
    uint32_t prefill_chunk_cap = 1024;
    uint32_t batch_varloop_passes = ModelConfig::default_loop_passes;
    bool varloop_research_mode = false;
    bool capture_pass_hiddens = false; // True when batch_varloop_passes > 5 for rho_osc check
    SharedEvent* grammar_sync_event = nullptr;
    GrammarStepCallback grammar_step_fn;
};

struct EngineSequenceOutput {
    uint64_t sequence_id = 0;
    std::vector<TokenId> emitted_tokens;    // Verified emitted tokens (1 for plain/prefill; 1..gamma+1 DSpark)
    std::vector<TokenId> drafted_tokens;    // Tokens proposed by DSpark before target verify
    uint32_t drafted_count = 0;
    uint32_t accepted_draft_count = 0;
    bool finished_prefill_chunk = false;

    // Optional varloop oscillation telemetry (populated when N > 5)
    std::vector<std::vector<float>> pass_hiddens;
    std::vector<float> pass_delta_cosines;
    uint32_t effective_varloop_passes = ModelConfig::default_loop_passes;
    bool oscillation_halted_in_engine = false;
};

struct EngineBatchResult {
    std::vector<EngineSequenceOutput> prefill_outputs;
    std::vector<EngineSequenceOutput> decode_outputs;
    double gpu_duration_ms = 0.0;  // Encoder-boundary CounterHeap / CommitFeedback duration
    double wall_duration_ms = 0.0;
    uint32_t total_prefill_tokens = 0;
    uint32_t total_decode_tokens = 0;
};

class ExecutionEngine {
public:
    virtual ~ExecutionEngine() = default;

    [[nodiscard]] virtual Result<EngineBatchResult> execute_step(
        const EngineBatchRequest& batch) = 0;

    // Lifecycle hooks for permanently pinned per-agent 40x SWA + 192x SConv RAM slots.
    virtual void on_slot_allocated(uint32_t slot_id, uint64_t sequence_id) {
        (void)slot_id;
        (void)sequence_id;
    }

    virtual void on_slot_released(uint32_t slot_id, uint64_t sequence_id) {
        (void)slot_id;
        (void)sequence_id;
    }

    [[nodiscard]] virtual PrecisionProfile precision_profile() const noexcept {
        return PrecisionProfile::TurboSafe;
    }

    [[nodiscard]] virtual bool supports_dspark() const noexcept { return true; }
    [[nodiscard]] virtual std::string model_id() const { return "inkling-2-mini"; }
};

// -----------------------------------------------------------------------------
// Scheduler Configuration, Request Submission & Telemetry
// -----------------------------------------------------------------------------
struct SchedulerConfig {
    uint32_t max_batch_size = 16;             // Supports B = 1..16+ permanently pinned agents
    uint32_t solo_prefill_chunk_size = 1024;  // Solo prefill C (thermally stepped 1024..128)
    uint32_t piggyback_chunk_size = 256;      // Multi-agent piggybacked prefill C = 256 (SRPF)
    uint32_t srpf_max_deferrals = 8;          // Anti-starvation bound for 64K+ background prefills

    bool enable_dspark = true;
    uint32_t dspark_gamma = 5;                // Ragged DSpark gamma in [4..6]
    bool enable_async_nvme_persistence = true;
    uint32_t nvme_snapshot_interval_completions = 4;

    VarloopPolicy varloop{};
    ThermalCruiseConfig thermal{};
};

struct ScheduledTokenEvent {
    TokenId token_id = -1;
    bool is_final = false;
    std::string finish_reason; // "stop", "length", "cancelled", "error"
    std::string error_message;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t radix_hit_tokens = 0;
    uint32_t effective_varloop_passes = ModelConfig::default_loop_passes;
    double ttft_ms = 0.0;
    double decode_tok_per_sec = 0.0;
};

struct SchedulerRequest {
    std::string request_id;
    std::vector<TokenId> prompt_tokens;
    std::vector<ImagePayload> images;

    uint32_t max_tokens = 4096;
    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    std::optional<uint64_t> seed;
    std::vector<TokenId> stop_token_ids = {ModelConfig::eos_token_id};

    // Optional explicit per-request varloop passes N in [1..10].
    // If unset, inherits the scheduler's current turn-boundary varloop passes.
    std::optional<uint32_t> varloop_passes;

    // Optional grammar constraint (either compiled grammar or custom/mock session).
    std::shared_ptr<const CompiledGrammar> compiled_grammar;
    std::unique_ptr<GrammarSession> grammar_session;

    // Cooperative cancellation token.
    std::shared_ptr<std::atomic<bool>> cancel_flag;

    // Token callback invoked per verified token and once more on finalization.
    // Returning false requests immediate cancellation.
    std::function<bool(const ScheduledTokenEvent&)> on_token;
};

struct SchedulerStats {
    uint32_t active_streams = 0;
    uint32_t active_decoding_streams = 0;
    uint32_t active_prefilling_streams = 0;
    uint32_t queued_requests = 0;
    uint32_t pinned_slots_in_use = 0;
    uint32_t max_batch_size = 16;

    uint64_t total_requests_submitted = 0;
    uint64_t total_requests_completed = 0;
    uint64_t total_requests_cancelled = 0;
    uint64_t total_steps_executed = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_completion_tokens = 0;

    // Zero-eviction invariant counter (MUST remain 0 on 128 GB M5 Max!)
    uint64_t swa_eviction_count = 0;

    // Throughput & latency
    double decode_tok_per_sec = 0.0;
    double prefill_tok_per_sec = 0.0;
    double avg_ttft_ms = 0.0;
    double p99_ttft_ms = 0.0;

    // Radix & ANE overlap
    uint64_t radix_hit_tokens = 0;
    uint64_t radix_miss_tokens = 0;
    uint64_t radix_anchor_restores = 0;
    uint64_t vision_dispatches = 0;
    uint64_t vision_overlapped_text_tokens = 0;

    // DSpark & Grammar FSM overlap
    uint64_t dspark_drafted_tokens = 0;
    uint64_t dspark_accepted_tokens = 0;
    double dspark_acceptance_rate = 0.0;
    uint64_t grammar_masks_computed = 0;
    uint64_t grammar_bypass_count = 0;
    uint64_t grammar_rollbacks = 0;
    uint64_t grammar_rolled_back_tokens = 0;

    // Isolated varloop & oscillation guard
    bool varloop_research_mode = false;
    uint32_t current_turn_varloop_passes = 3;
    uint64_t varloop_dspark_suppressions = 0;
    uint64_t varloop_oscillation_guards_triggered = 0;

    // Thermal Cruise summary
    ThermalCruiseStats thermal;
    RadixCacheStats radix;
};

// -----------------------------------------------------------------------------
// Dedicated Super-Core #1 Grammar Worker (QOS_CLASS_USER_INTERACTIVE, Zero Spin)
// -----------------------------------------------------------------------------
class SuperCoreGrammarWorker {
public:
    SuperCoreGrammarWorker();
    ~SuperCoreGrammarWorker();

    SuperCoreGrammarWorker(const SuperCoreGrammarWorker&) = delete;
    SuperCoreGrammarWorker& operator=(const SuperCoreGrammarWorker&) = delete;

    void start();
    void stop();

    // Runs fn() on the dedicated Super-Core thread and returns its result.
    template <typename Fn>
    auto run_sync(Fn&& fn) -> decltype(fn()) {
        auto fut = submit(std::forward<Fn>(fn));
        return fut.get();
    }

    template <typename Fn>
    auto submit(Fn&& fn) -> std::future<decltype(fn())> {
        using Ret = decltype(fn());
        auto task = std::make_shared<std::packaged_task<Ret()>>(std::forward<Fn>(fn));
        auto fut = task->get_future();
        enqueue([task]() { (*task)(); });
        return fut;
    }

    [[nodiscard]] bool is_running() const noexcept {
        return running_.load(std::memory_order_acquire);
    }

private:
    void enqueue(std::function<void()> task);
    void worker_loop();

    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    bool stop_requested_ = false;
};

// -----------------------------------------------------------------------------
// 16-Agent Continuous Batching Scheduler
// -----------------------------------------------------------------------------
class Scheduler {
public:
    Scheduler(
        SchedulerConfig config,
        std::shared_ptr<ExecutionEngine> engine,
        std::shared_ptr<PrefixCacheInterface> prefix_cache = nullptr,
        std::shared_ptr<VisionEncoderInterface> vision_encoder = nullptr,
        std::shared_ptr<ThermalCruise> thermal_cruise = nullptr,
        const Top32kTable* top32k_table = nullptr,
        SharedEvent* grammar_sync_event = nullptr);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // Starts the zero-spin scheduler background thread + Super-Core grammar thread.
    void start();

    // Gracefully stops threads, cancels/drains pending requests, and flushes NVMe snapshots.
    void stop(bool flush_nvme_snapshots = true);

    // Enqueues a generation request and returns its unique sequence ID.
    [[nodiscard]] uint64_t submit(SchedulerRequest request);

    // Manually advances exactly one lockstep batching step (ideal for deterministic CPU tests).
    // Returns true if work was executed, false if idle.
    bool step_once();

    // Turn-boundary varloop N configuration (N in [1..10]). Applies cleanly to new turns.
    [[nodiscard]] Status set_turn_varloop_passes(uint32_t num_passes);
    [[nodiscard]] uint32_t turn_varloop_passes() const noexcept;

    [[nodiscard]] const SchedulerConfig& config() const noexcept { return config_; }
    [[nodiscard]] ThermalCruise& thermal_cruise() noexcept { return *thermal_cruise_; }
    [[nodiscard]] const ThermalCruise& thermal_cruise() const noexcept { return *thermal_cruise_; }
    [[nodiscard]] ExecutionEngine& engine() noexcept { return *engine_; }
    [[nodiscard]] const ExecutionEngine& engine() const noexcept { return *engine_; }
    [[nodiscard]] SchedulerStats stats() const;
    [[nodiscard]] Status flush_nvme_snapshots();

private:
    enum class SeqPhase : uint8_t {
        Prefilling = 0,
        Decoding = 1,
    };

    struct ActiveSequence {
        uint64_t seq_id = 0;
        uint64_t arrival_order = 0;
        uint32_t slot_id = 0; // Permanently pinned in RAM (zero SWA/SConv eviction)
        SeqPhase phase = SeqPhase::Prefilling;

        SchedulerRequest req;
        uint32_t prefill_cursor = 0;
        uint32_t radix_hit_tokens = 0;
        uint32_t kv_pos = 0;
        uint32_t completion_tokens = 0;
        uint32_t srpf_deferrals = 0;
        TokenId last_emitted_token = ModelConfig::pad_token_id;
        std::vector<TokenId> generated_tokens;

        // Varloop per-sequence state
        uint32_t requested_varloop_passes = ModelConfig::default_loop_passes;
        uint32_t effective_varloop_passes = ModelConfig::default_loop_passes;
        bool dspark_enabled = false;
        bool allow_lazy_backfill = true;
        bool oscillation_triggered = false;
        float last_rho_osc = 1.0f;

        // Multimodal ANE ViT async overlap state
        bool has_vision = false;
        bool vision_ready = false;
        uint32_t first_image_token_pos = UINT32_MAX;
        std::vector<uint32_t> image_token_positions;
        std::future<Result<VisionEncodeResult>> vision_future;
        std::shared_ptr<const VisionEncodeResult> vision_result;

        // Grammar FSM overlap state (executed on Super Core #1)
        std::unique_ptr<GrammarSession> grammar;
        uint32_t speculative_grammar_pushed = 0;
        bool last_grammar_bypassed = false;

        // Timing
        std::chrono::steady_clock::time_point submitted_at;
        std::chrono::steady_clock::time_point first_token_at;
        bool first_token_recorded = false;
        double ttft_ms = 0.0;
    };

    struct QueuedRequest {
        uint64_t seq_id = 0;
        SchedulerRequest req;
    };

    struct PendingCallback {
        uint64_t seq_id = 0;
        std::function<bool(const ScheduledTokenEvent&)> fn;
        ScheduledTokenEvent event;
    };

    void scheduler_loop();
    void admit_waiting_locked(std::vector<PendingCallback>& callbacks);
    void finalize_sequence_locked(
        ActiveSequence& seq,
        std::string finish_reason,
        std::string error_message,
        bool save_radix_snapshot,
        std::vector<PendingCallback>& callbacks);
    void release_slot_locked(uint32_t slot_id, uint64_t seq_id);
    [[nodiscard]] std::optional<uint32_t> allocate_free_slot_locked();
    void record_ttft_locked(double ttft_ms);

    SchedulerConfig config_;
    std::shared_ptr<ExecutionEngine> engine_;
    std::shared_ptr<PrefixCacheInterface> prefix_cache_;
    std::shared_ptr<VisionEncoderInterface> vision_encoder_;
    std::shared_ptr<ThermalCruise> thermal_cruise_;
    const Top32kTable* top32k_table_ = nullptr;
    SharedEvent* grammar_sync_event_ = nullptr;

    SuperCoreGrammarWorker grammar_worker_;

    mutable std::mutex mutex_;
    std::condition_variable work_cv_;
    std::thread loop_thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

    std::atomic<uint64_t> next_seq_id_{1};
    uint64_t next_arrival_order_ = 0;
    uint64_t next_grammar_event_val_ = 0;
    uint32_t last_served_varloop_n_ = 0;
    std::atomic<uint32_t> turn_varloop_passes_{ModelConfig::default_loop_passes};

    std::deque<QueuedRequest> waiting_queue_;
    std::vector<std::unique_ptr<ActiveSequence>> active_seqs_;
    std::vector<bool> slot_in_use_;

    // Rolling metrics
    uint64_t total_requests_submitted_ = 0;
    uint64_t total_requests_completed_ = 0;
    uint64_t total_requests_cancelled_ = 0;
    uint64_t total_steps_executed_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_completion_tokens_ = 0;
    uint64_t completions_since_nvme_flush_ = 0;

    uint64_t radix_hit_tokens_ = 0;
    uint64_t radix_miss_tokens_ = 0;
    uint64_t radix_anchor_restores_ = 0;
    uint64_t vision_dispatches_ = 0;
    uint64_t vision_overlapped_text_tokens_ = 0;

    uint64_t dspark_drafted_tokens_ = 0;
    uint64_t dspark_accepted_tokens_ = 0;
    uint64_t grammar_masks_computed_ = 0;
    uint64_t grammar_bypass_count_ = 0;
    uint64_t grammar_rollbacks_ = 0;
    uint64_t grammar_rolled_back_tokens_ = 0;

    uint64_t varloop_dspark_suppressions_ = 0;
    uint64_t varloop_oscillation_guards_triggered_ = 0;

    double ema_decode_tok_s_ = 0.0;
    double ema_prefill_tok_s_ = 0.0;
    std::deque<double> recent_ttft_ms_;
    static constexpr size_t kMaxTtftWindow = 512;
};

// -----------------------------------------------------------------------------
// InferenceBackend Bridge (Connects HttpRouter / octoling -> Scheduler)
// -----------------------------------------------------------------------------
class SchedulerBackend final : public InferenceBackend {
public:
    using TokenDecodeFn = std::function<std::string(TokenId)>;

    SchedulerBackend(
        std::shared_ptr<Scheduler> scheduler,
        std::shared_ptr<const Tokenizer> tokenizer = nullptr,
        TokenDecodeFn fallback_token_decoder = {});
    ~SchedulerBackend() override = default;

    [[nodiscard]] std::vector<ModelInfo> list_models() const override;
    [[nodiscard]] HealthStatus get_health() const override;
    [[nodiscard]] MetricsSnapshot get_metrics() const override;

    void generate(
        const GenerationRequest& req,
        const std::function<bool(const StreamChunk&)>& on_chunk) override;

private:
    [[nodiscard]] std::string decode_single_token(TokenId id) const;

    std::shared_ptr<Scheduler> scheduler_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    TokenDecodeFn fallback_token_decoder_;
    std::chrono::steady_clock::time_point started_at_;
};

} // namespace octoling
