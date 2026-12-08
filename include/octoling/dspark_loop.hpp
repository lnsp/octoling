#pragma once

#include "octoling/grammar.hpp"
#include "octoling/metal4_hal.hpp"
#include "octoling/target_graph.hpp"
#include "octoling/types.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace octoling {

// -----------------------------------------------------------------------------
// Empirical Throughput Stopping Law (Pillar 3)
// Halts drafting when:
//   (1 + E[acc(K+1)]) / (T_draft(K+1) + T_verify(K+2))
//     < (1 + E[acc(K)]) / (T_draft(K) + T_verify(K+1))
// over (B, rho_hat, S). Disables W=2 trees unconditionally when grammar is active.
// -----------------------------------------------------------------------------
struct StoppingLawConfig {
    uint32_t min_draft_k = 1;
    uint32_t max_draft_k = 6;            // Ragged multi-agent gamma in 4..6
    uint32_t draft_base_logit_slots = 4; // Mode-1 batched va_lm_head slots per single DRAM pass (fast 4-slot grp4!)
    float initial_rho_hat = 0.78f;       // Initial acceptance rate estimate
    float ema_alpha = 0.15f;             // Online calibration smoothing
    double draft_fixed_ms_b1 = 2.35;     // 1 Block-8 DFlare + 1 batched 6-slot Mode-1 pass
    double draft_step_ms_b1 = 0.08;      // Marginal Mode-2 Rank-256 Markov step/tok
    double draft_step_ms_per_seq = 0.08; // Marginal batch overhead per active stream
    double verify_base_ms_b1 = 14.0;     // Base B=1 target verify time (M=1 plain decode, online-calibrated)
    double verify_m2_jump_ratio = 0.08;  // M=1 -> M>=2 one-time SmallNA + Plan/Combine jump fraction of base
    double verify_moe8_cost_ratio = 0.33; // Dedup C2a+C2b cost per additional 8 unique experts fraction of base
    double verify_ms_per_tok = 1.15;     // Legacy linear slope field (retained for source compatibility)
    double kv_ms_per_100k_ctx = 1.8;     // Context-length S scaling term
    bool allow_tree_width_2 = false;     // Optional W=2 tree when unconstrained
};

class EmpiricalStoppingLaw {
public:
    explicit EmpiricalStoppingLaw(StoppingLawConfig cfg = {}) noexcept;

    [[nodiscard]] double expected_accepted(uint32_t k) const noexcept;
    [[nodiscard]] double predict_draft_ms(uint32_t k, uint32_t batch_size, uint32_t context_len) const noexcept;
    [[nodiscard]] double predict_verify_ms(uint32_t verify_tokens, uint32_t batch_size, uint32_t context_len) const noexcept;
    [[nodiscard]] double predicted_throughput_tok_s(uint32_t k, uint32_t batch_size, uint32_t context_len) const noexcept;

    // Returns true iff advancing from current_k -> current_k + 1 strictly improves throughput.
    [[nodiscard]] bool should_continue_drafting(
        uint32_t current_k,
        uint32_t batch_size,
        uint32_t context_len,
        bool grammar_active) const noexcept;

    [[nodiscard]] uint32_t optimal_k(
        uint32_t batch_size,
        uint32_t context_len,
        bool grammar_active) const noexcept;

    // Pillar 3 hard rule: ALWAYS returns false when grammar_active == true.
    [[nodiscard]] bool tree_width_2_enabled(bool grammar_active) const noexcept;

    // Online calibration update after each verify cycle.
    void observe_cycle(
        uint32_t drafted_tokens,
        uint32_t accepted_tokens,
        double observed_draft_ms,
        double observed_verify_ms,
        uint32_t batch_size,
        uint32_t context_len) noexcept;

    [[nodiscard]] float rho_hat() const noexcept { return rho_hat_; }
    [[nodiscard]] const StoppingLawConfig& config() const noexcept { return cfg_; }

private:
    StoppingLawConfig cfg_;
    float rho_hat_ = 0.78f;
    double ema_accepted_ = 0.78;
    double ema_tested_ = 1.0;
    double est_draft_fixed_ms_ = 2.35;
    double est_draft_step_ms_ = 0.08;
    double est_verify_base_ms_ = 14.0;
};

// -----------------------------------------------------------------------------
// Exact Distribution-Preserving Speculative Rejection Sampling
// -----------------------------------------------------------------------------
struct SamplingParams {
    float temperature = 0.0f;  // 0.0f => deterministic greedy argmax
    float top_p = 1.0f;
    uint32_t top_k = 0;        // 0 => disabled
    uint64_t seed = 0x9e3779b97f4a7c15ull;
};

struct VerifyOutcome {
    std::vector<TokenId> emitted_tokens; // Accepted draft tokens + 1 resampled/bonus token
    uint32_t num_draft_accepted = 0;     // In [0 .. draft_tokens.size()]
    bool all_draft_accepted = false;     // True => emitted bonus token from target[K]
    uint32_t first_rejected_index = 0;   // Equal to num_draft_accepted
};

class SpeculativeRejectionSampler {
public:
    // Applies temperature/top-k/top-p softmax over [0 .. valid_vocab_end), hard-zeroing >= 200,058.
    static void logits_to_probs(
        std::span<const float> logits,
        const SamplingParams& params,
        std::vector<float>& out_probs,
        uint32_t valid_vocab_end = ModelConfig::real_vocab_end);

    // Deterministic greedy verification (bit-exact match with K=0 target argmax).
    // target_logits_flat has (K + 1) rows of width vocab_stride.
    [[nodiscard]] static VerifyOutcome verify_greedy(
        std::span<const TokenId> draft_tokens,
        std::span<const float> target_logits_flat,
        uint32_t vocab_stride,
        uint32_t valid_vocab_end = ModelConfig::real_vocab_end);

    // Exact stochastic rejection sampling (Leviathan/Chen):
    //   Accept draft x_k with prob min(1, p_target(x_k) / q_draft(x_k));
    //   On first rejection, sample from norm(max(0, p_target - q_draft));
    //   If all K accepted, sample bonus token from p_target[K].
    [[nodiscard]] static VerifyOutcome verify_stochastic(
        std::span<const TokenId> draft_tokens,
        std::span<const std::vector<float>> draft_probs,
        std::span<const float> target_logits_flat,
        uint32_t vocab_stride,
        const SamplingParams& params,
        uint64_t& rng_state,
        uint32_t valid_vocab_end = ModelConfig::real_vocab_end);

    // Sample a single token from a probability distribution (or argmax if temperature == 0).
    [[nodiscard]] static TokenId sample_from_probs(
        std::span<const float> probs,
        uint64_t& rng_state) noexcept;

    [[nodiscard]] static TokenId argmax_valid(
        std::span<const float> logits,
        uint32_t valid_vocab_end = ModelConfig::real_vocab_end) noexcept;
};

// -----------------------------------------------------------------------------
// Separate DSpark Draft Encoder Loop (N == 3 Locked, DFlare + Markov RNN)
// Runs OUTSIDE the 48-visit TargetGraph encoder with queue-level MTLSharedEvent
// handoffs to Super Core #1 (GrammarMatcher) and Empty-Intersection Bypass.
// -----------------------------------------------------------------------------
struct DSparkSequenceInput {
    uint32_t seq_id = 0;
    TokenId last_accepted_token = ModelConfig::pad_token_id;
    uint32_t seq_pos = 0;
    uint32_t context_len = 0;
    uint32_t max_gamma = 5;             // Ragged per-agent cap (typically 4..6)
    bool grammar_constrained = false;
    SamplingParams sampling{};
    GPUAddress va_dspark_kv = 0;        // 3-layer DFlare KV cache (layers 0,2 SWA; layer 1 Global)
    GPUAddress va_markov_rnn_state = 0; // Markov RNN hidden state [256] BF16
};

struct DSparkSequenceDraft {
    uint32_t seq_id = 0;
    std::vector<TokenId> draft_tokens;           // Length K_eff in [0 .. max_gamma]
    std::vector<std::vector<float>> draft_probs; // Optional full-vocab q_draft for stochastic verify
    uint32_t top32k_bypasses = 0;                // Count of Empty-Intersection Guard full-201k bypasses
    bool halted_by_grammar_empty = false;        // True if K_eff halted cleanly at 0 (zero NaNs)
};

struct DSparkTelemetry {
    double total_draft_gpu_ms = 0.0;
    double total_grammar_cpu_ms = 0.0;
    uint32_t steps_executed = 0;
    uint32_t total_tokens_drafted = 0;
    uint32_t top32k_bypass_count = 0;
    bool tree_width_2_used = false;
};

struct DSparkBatchResult {
    std::vector<DSparkSequenceDraft> drafts;
    uint64_t draft_done_event_value = 0;
    DSparkTelemetry telemetry;
};

// Super Core #1 Grammar Callback invoked between draft steps after queue-level SharedEvent sync.
// Must return GrammarMaskResult (with Empty-Intersection Guard fields populated).
using DSparkGrammarCallback = std::function<GrammarMaskResult(
    uint32_t seq_index,
    uint32_t draft_step_k,
    TokenId last_token)>;

struct DSparkLoopConfig {
    PrecisionProfile profile = PrecisionProfile::TurboSafe;
    bool use_top32k_head = true;           // Top-32k W4 head + 128 KB remap LUT
    bool allow_full_201k_bypass = true;    // Bypass to full 201k head when Top32k & V_allowed == 0
    uint32_t max_batch_seqs = 16;
    GPUAddress va_global_descriptor = 0;   // Ink5GlobalDescriptor (contains mtp_layers[3] & markov_head)
    const Top32kTable* top32k_table = nullptr;
    StoppingLawConfig stopping_law{};
};

// Explicit draft head routing decision for Empty-Intersection Guard verification
enum class DraftHeadRoute : uint8_t {
    Top32kHead = 0,       // Normal fast path (40.1 MB W4 head)
    Full201kBypass = 1,   // Empty intersection with Top-32k -> full 201k draft head
    HaltZeroDraft = 2,    // Empty intersection and full-201k bypass disabled (or 0 allowed tokens) -> K_eff=0
};

[[nodiscard]] DraftHeadRoute select_draft_head_route(
    bool use_top32k_head,
    bool allow_full_201k_bypass,
    const GrammarMaskResult* grammar_mask) noexcept;

class DSparkDraftLoop {
public:
    DSparkDraftLoop() noexcept = default;
    ~DSparkDraftLoop() = default;
    DSparkDraftLoop(DSparkDraftLoop&&) noexcept = default;
    DSparkDraftLoop& operator=(DSparkDraftLoop&&) noexcept = default;
    DSparkDraftLoop(const DSparkDraftLoop&) = delete;
    DSparkDraftLoop& operator=(const DSparkDraftLoop&) = delete;

    [[nodiscard]] static Result<DSparkDraftLoop> create(
        Metal4Device& device,
        const PipelineRegistry& registry,
        const DSparkLoopConfig& cfg,
        ResidencySet* residency_set = nullptr);

    // Hard N == 3 invariant check.
    [[nodiscard]] static Status validate_loop_count(uint32_t num_passes) noexcept;

    // Resolves and validates [4, M, 2304] tap buffer params (params.reserved[1] = tap_stride,
    // params.reserved[2] = tap_tok_offset). Returns {0, 0} when M == B and offset == 0.
    [[nodiscard]] static Result<std::pair<uint32_t, uint32_t>> resolve_tap_layout_params(
        uint32_t batch_size,
        uint32_t tap_token_stride,
        uint32_t tap_token_offset);

    // Executes the separate DSpark draft encoder loop (waits on target_done_event at target_done_val,
    // fuses the 4 taps [5, 23, 41, 48] via fuse_weight [4,4], runs 3 DFlare layers + markov_head,
    // synchronizes with Super Core #1 grammar FSM via queue-level MTLSharedEvent after each step,
    // enforces Empty-Intersection Guard + Empirical Throughput Stopping Law).
    // tap_token_stride / tap_token_offset address unified [4, M, 2304] tap planes when M > B (0 => M == B).
    [[nodiscard]] Result<DSparkBatchResult> draft_batch(
        uint32_t num_passes,
        GPUAddress va_target_taps,
        const SharedEvent* target_done_event,
        uint64_t target_done_value,
        std::span<const DSparkSequenceInput> sequences,
        const DSparkGrammarCallback& grammar_cb = {},
        uint32_t tap_token_stride = 0,
        uint32_t tap_token_offset = 0);

    [[nodiscard]] EmpiricalStoppingLaw& stopping_law() noexcept { return stopping_law_; }
    [[nodiscard]] const EmpiricalStoppingLaw& stopping_law() const noexcept { return stopping_law_; }
    [[nodiscard]] const DSparkLoopConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const SharedEvent& step_sync_event() const noexcept { return step_event_; }

private:
    DSparkLoopConfig cfg_;
    EmpiricalStoppingLaw stopping_law_;
    const PipelineRegistry* registry_ = nullptr;
    CommandQueue draft_queue_; // Separate Metal 4 command queue for legal queue-level SharedEvent overlap
    TripleBufferedCommandRing draft_ring_;
    SharedEvent step_event_;
    CounterHeap counter_heap_;
    MetalBuffer draft_scratch_buf_;
    MetalBuffer grammar_mask_buf_; // 25,136 B SLC-resident bitmask staging for GPU logit masking
    MetalBuffer draft_logits_buf_; // [max_batch_seqs, 201088] FP32 (or 32768 on Top-32k path)
    MetalBuffer u256_buf_;         // [200064, 256] BF16 (97.69 MiB): exact W_unembed @ W_hidden_out
    MetalBuffer base_logits_buf_;  // [max_batch_seqs, 7, 200064] FP32 (5.34 MiB @ B=1, SLC-resident)
    bool u256_ready_ = false;
    uint64_t next_step_event_val_ = 0;
};

} // namespace octoling
