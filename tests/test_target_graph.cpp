#include "octoling/dspark_loop.hpp"
#include "octoling/target_graph.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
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

void test_visit_schedules_and_varloop() {
    std::printf("[TEST] Visit schedules N=1..10 & DSpark N==3 lock...\n");

    // Reject invalid loop counts
    CHECK(!build_visit_schedule(0).has_value(), "N=0 rejected");
    CHECK(!build_visit_schedule(11).has_value(), "N=11 rejected");
    CHECK(DSparkDraftLoop::validate_loop_count(3).has_value(), "DSpark allows N=3");

    for (uint32_t N = 1; N <= 10; ++N) {
        auto sched_res = build_visit_schedule(N); // Default mode 1 (verified SGLang #50/#53)
        CHECK(sched_res.has_value(), "build_visit_schedule succeeds for N in 1..10");
        if (!sched_res) continue;
        const auto& s = *sched_res;

        const uint32_t expected_visits = 6u + 12u * N + 6u;
        CHECK(s.size() == expected_visits, "visit count == 6 + 12*N + 6");

        uint32_t glob_cnt = 0, swa_cnt = 0, three_in_cnt = 0, ctrl_cnt = 0, tap_cnt = 0;
        for (uint32_t v = 0; v < expected_visits; ++v) {
            CHECK(s[v].visit_idx == v, "monotonic visit_idx");
            CHECK(s[v].sconv_state_idx == v, "sconv_state_idx == visit_idx");
            if (s[v].is_global) ++glob_cnt;
            else ++swa_cnt;
            if (s[v].is_3_input) ++three_in_cnt;
            if (s[v].has_controllers) ++ctrl_cnt;
            if (s[v].dspark_tap_slot >= 0) ++tap_cnt;
        }

        CHECK(glob_cnt == 2u + 2u * N, "global visit count == 2 + 2*N");
        CHECK(swa_cnt == 10u + 10u * N, "SWA visit count == 10 + 10*N");
        CHECK(ctrl_cnt == 12u * (N - 1u), "controller visits == 12*(N-1)");

        if (N == 3) {
            CHECK(expected_visits == 48, "N=3 => 48 visits");
            CHECK(glob_cnt == 8 && swa_cnt == 40, "N=3 => 8 global + 40 SWA");
            CHECK(three_in_cnt == 28, "N=3 => 28 3-input visits (8 global + 20 local P2/P3)");
            CHECK(ctrl_cnt == 24, "N=3 => 24 controller visits");
            CHECK(tap_cnt == 3, "default mode 1 => 3 in-visit taps (post-V4, post-V22, post-V40) + post-norm slot 3");
            CHECK(s[4].dspark_tap_slot == 0 && s[22].dspark_tap_slot == 1 &&
                      s[40].dspark_tap_slot == 2 && s[47].dspark_tap_slot == -1,
                  "default mode 1 verified SGLang pre-visit tap slots at post-V4, post-V22, post-V40");
        } else {
            CHECK(tap_cnt == 0, "N != 3 MUST disable all DSpark taps");
            auto lock_res = DSparkDraftLoop::validate_loop_count(N);
            CHECK(!lock_res && lock_res.error().code == ErrorCode::Unsupported,
                  "DSparkDraftLoop rejects N != 3");
        }
    }

    // Mode 0 (legacy post-visit fallback) tap slots for N=3
    auto m0 = build_visit_schedule(3, 0);
    CHECK(m0.has_value(), "mode 0 schedule valid");
    if (m0) {
        CHECK((*m0)[5].dspark_tap_slot == 0 && (*m0)[23].dspark_tap_slot == 1 &&
                  (*m0)[41].dspark_tap_slot == 2 && (*m0)[47].dspark_tap_slot == -1,
              "mode 0 legacy tap slots at V5, V23, V41 (+ post-norm slot 3)");
    }
    // Mode 2 (legacy all-4 in-visit) tap slots for N=3
    auto m2 = build_visit_schedule(3, 2);
    CHECK(m2.has_value(), "mode 2 schedule valid");
    if (m2) {
        CHECK((*m2)[4].dspark_tap_slot == 0 && (*m2)[22].dspark_tap_slot == 1 &&
                  (*m2)[40].dspark_tap_slot == 2 && (*m2)[47].dspark_tap_slot == 3,
              "mode 2 all-4 in-visit tap slots at V4, V22, V40, V47");
    }
}

void test_scratchpad_budget_enforcement() {
    std::printf("[TEST] Scratchpad <= 350 MiB Pillar 4 enforcement...\n");

    // Standard solo prefill C=1024, B_log=64, N=3
    auto solo = ScratchpadLayout::compute(1024, 64, 3);
    CHECK(solo.has_value(), "C=1024, B_log=64, N=3 fits within 350 MiB");
    if (solo) {
        std::printf("  Scratchpad (C=1024, B_log=64, N=3): %.2f MiB / 350.00 MiB\n",
                    static_cast<double>(solo->total_bytes) / (1024.0 * 1024.0));
        CHECK(solo->total_bytes <= kMaxScratchpadBytes, "solo <= 350 MiB");
        CHECK(is_aligned(solo->total_bytes, kPageSize), "16 KiB-aligned total_bytes");
        CHECK(solo->max_attn_res_blocks == 8u, "fixed 8 AttnRes block slots");
        CHECK(solo->off_prev_pass_blocks > solo->off_attn_res_blocks, "separate off_prev_pass_blocks allocated");
        CHECK(solo->off_prelude_hidden > solo->off_prev_pass_blocks, "separate off_prelude_hidden allocated");
        CHECK(solo->off_moe_slot_buf > solo->off_moe_h_ff, "separate [M,8,2304] off_moe_slot_buf allocated");
        CHECK(solo->off_splitk_lse == solo->off_splitk_partial, "packed 130-float split-K scratchpad");
        CHECK(solo->off_router_logits - solo->off_splitk_partial >=
                  3ull * 40ull * ModelConfig::n_heads * 130ull * sizeof(float),
              "split-K scratch holds [min(M,3), 40, 24, 130] FP32");
        CHECK(solo->off_logits_fp32 - solo->off_dspark_taps >=
                  4ull * 1024ull * ModelConfig::d_model * sizeof(uint16_t),
              "dspark_taps sized to [4, M, 2304] BF16 (overflow-free for M > B_log)");
    }

    // Small N=1 and max_logit_rows=1 with M=3 must STILL have 8 AttnRes slots & 3 split-K rows
    auto edge = ScratchpadLayout::compute(3, 1, 1);
    CHECK(edge.has_value(), "C=3, B_log=1, N=1 scratchpad ok");
    if (edge) {
        CHECK(edge->max_attn_res_blocks == 8u, "N=1 still allocates 8 AttnRes block slots");
        CHECK(edge->off_router_logits - edge->off_splitk_partial >=
                  3ull * 40ull * ModelConfig::n_heads * 130ull * sizeof(float),
              "M=3, B_log=1 split-K still allocates 3 rows");
    }

    // Multi-agent varloop max N=10 at C=256, B_log=16
    auto varloop_l = ScratchpadLayout::compute(256, 16, 10);
    CHECK(varloop_l.has_value(), "C=256, B_log=16, N=10 fits within 350 MiB");
    if (varloop_l) {
        std::printf("  Scratchpad (C=256, B_log=16, N=10): %.2f MiB / 350.00 MiB\n",
                    static_cast<double>(varloop_l->total_bytes) / (1024.0 * 1024.0));
        CHECK(varloop_l->total_bytes <= kMaxScratchpadBytes, "varloop <= 350 MiB");
    }

    // Oversized configuration MUST fail cleanly with OutOfMemory
    auto too_big = ScratchpadLayout::compute(4096, 256, 10);
    CHECK(!too_big && too_big.error().code == ErrorCode::OutOfMemory,
          "oversized scratchpad rejected (> 350 MiB)");
}

void test_target_dispatch_planner() {
    std::printf("[TEST] TargetGraph::plan_step regime selection & invariants...\n");

    TargetGraphConfig cfg;
    cfg.profile = PrecisionProfile::TurboSafe;
    cfg.max_chunk_tokens = 1024;
    cfg.max_logit_rows = 64;
    cfg.max_loop_passes = 10;
    cfg.has_arena3_int8_mirror = true;

    // 1. Decode B=1, N=3
    {
        std::array<TokenId, 1> toks = {42};
        std::array<uint32_t, 1> pos = {100};
        std::array<uint32_t, 1> seq_ids = {0};
        std::array<SequenceSlotState, 1> seqs = {SequenceSlotState{.seq_id = 0, .kv_seq_len = 100}};
        std::array<uint32_t, 1> log_idx = {0};

        TargetBatchInput in;
        in.token_ids = toks;
        in.token_positions = pos;
        in.token_seq_indices = seq_ids;
        in.sequences = seqs;
        in.logit_token_indices = log_idx;
        in.num_passes = 3;
        in.capture_dspark_taps = true;

        auto p = TargetGraph::plan_step(cfg, in);
        CHECK(p.has_value(), "B=1 decode plan ok");
        if (p) {
            std::printf("  B=1 N=3 plan: visits=%u dispatches=%u barriers=%u dram=%.2f GB\n",
                        p->num_visits, p->dispatches_total, p->barriers_total,
                        static_cast<double>(p->estimated_dram_bytes) / 1e9);
            CHECK(p->num_visits == 48, "48 visits");
            CHECK(p->moe_regime == MoeRegime::Decode2PassCoalesced, "B=1 => Decode2PassCoalesced");
            CHECK(p->capture_dspark_taps, "N=3 => DSpark taps enabled");
            CHECK(!p->use_arena3_int8_mirror, "B=1 never uses Arena 3 INT8 mirror");
            // 1 embed + 24*(2+4+5) + 24*(5+4+3+5) + 2 final/lm_head = 675 dispatches, 674 barriers (fused M==1 Top-8, Pre-Attn, RelPos+KV, Single-Split Sink+Gate)
            CHECK(p->dispatches_total == 675, "exact 675 dispatches for B=1 N=3");
            CHECK(p->barriers_total == 674, "exact 674 intra-encoder barriers for B=1 N=3");
        }

        // OOB token_seq_indices must be rejected
        std::array<uint32_t, 1> bad_seq = {1};
        in.token_seq_indices = bad_seq;
        auto bad_p = TargetGraph::plan_step(cfg, in);
        CHECK(!bad_p && bad_p.error().code == ErrorCode::InvalidArgument,
              "out-of-range token_seq_indices rejected");
    }

    // 2. Varloop N=6 MUST force DSpark taps OFF
    {
        std::array<TokenId, 1> toks = {42};
        std::array<uint32_t, 1> pos = {100};
        std::array<uint32_t, 1> seq_ids = {0};
        std::array<SequenceSlotState, 1> seqs = {SequenceSlotState{.seq_id = 0}};
        std::array<uint32_t, 1> log_idx = {0};

        TargetBatchInput in;
        in.token_ids = toks;
        in.token_positions = pos;
        in.token_seq_indices = seq_ids;
        in.sequences = seqs;
        in.logit_token_indices = log_idx;
        in.num_passes = 6;
        in.capture_dspark_taps = true; // Caller requests taps, planner must suppress!

        auto p = TargetGraph::plan_step(cfg, in);
        CHECK(p.has_value(), "N=6 varloop plan ok");
        if (p) {
            CHECK(p->num_visits == 84, "N=6 => 84 visits");
            CHECK(!p->capture_dspark_taps, "N=6 forces capture_dspark_taps=false");
        }
    }

    // 3. Prefill M=128 with Arena 3 INT8 mirror enabled -> PrefillArena3Int8Mirror
    {
        std::vector<TokenId> toks(128, 10);
        std::vector<uint32_t> pos(128);
        std::vector<uint32_t> seq_ids(128, 0);
        for (uint32_t i = 0; i < 128; ++i) pos[i] = i;
        std::array<SequenceSlotState, 2> seqs = {SequenceSlotState{.seq_id = 0}, SequenceSlotState{.seq_id = 1}};
        std::array<uint32_t, 1> log_idx = {127};

        TargetBatchInput in;
        in.token_ids = toks;
        in.token_positions = pos;
        in.token_seq_indices = seq_ids;
        in.sequences = seqs;
        in.logit_token_indices = log_idx;
        in.num_passes = 3;
        in.use_cascade_attention = true;
        in.prefer_arena3_int8_mirror = true;

        auto p = TargetGraph::plan_step(cfg, in);
        CHECK(p.has_value(), "M=128 prefill plan ok");
        if (p) {
            CHECK(p->moe_regime == MoeRegime::PrefillArena3Int8Mirror, "M>=64 + Arena3 => INT8 mirror");
            CHECK(p->use_arena3_int8_mirror, "use_arena3_int8_mirror == true");
            CHECK(p->use_cascade_attention, "multi-seq Cascade NA FlashAttention enabled");
        }
    }

    // Cosine similarity helper check (for varloop rho_osc < 0 guard)
    std::array<float, 4> u = {1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> v_neg = {-1.0f, 0.0f, 0.0f, 0.0f};
    CHECK(std::fabs(TargetGraph::compute_cosine_similarity(u, u) - 1.0f) < 1e-6f, "cos(u,u) == 1");
    CHECK(std::fabs(TargetGraph::compute_cosine_similarity(u, v_neg) + 1.0f) < 1e-6f, "cos(u,-u) == -1");
}

void test_stopping_law_and_empty_intersection() {
    std::printf("[TEST] EmpiricalStoppingLaw & Empty-Intersection Guard...\n");

    StoppingLawConfig scfg;
    scfg.max_draft_k = 6;
    scfg.initial_rho_hat = 0.80f;
    scfg.allow_tree_width_2 = true;

    EmpiricalStoppingLaw law(scfg);
    const uint32_t k_high = law.optimal_k(1, 4096, false);
    std::printf("  rho=0.80 -> optimal_k=%u (TPS=%.1f tok/s vs K=0 %.1f tok/s)\n",
                k_high, law.predicted_throughput_tok_s(k_high, 1, 4096),
                law.predicted_throughput_tok_s(0, 1, 4096));
    CHECK(k_high >= 3 && k_high <= 6, "high acceptance selects k in [3..6]");
    CHECK(law.predicted_throughput_tok_s(k_high, 1, 4096) > law.predicted_throughput_tok_s(0, 1, 4096),
          "optimal_k strictly improves throughput over K=0");

    // Hard Pillar 3 rule: W=2 tree disabled whenever grammar is active
    CHECK(law.tree_width_2_enabled(false), "W=2 allowed when unconstrained");
    CHECK(!law.tree_width_2_enabled(true), "W=2 MUST be disabled when xgrammar active");

    // Drive acceptance down to ~0 via observe_cycle -> stopping law must converge to K=0!
    for (int i = 0; i < 40; ++i) {
        law.observe_cycle(5, 0, 3.5, 13.0, 1, 4096);
    }
    const uint32_t k_low = law.optimal_k(1, 4096, false);
    std::printf("  after 0%% accept soak: rho_hat=%.4f -> optimal_k=%u\n", law.rho_hat(), k_low);
    CHECK(law.rho_hat() < 0.05f, "EMA rho_hat converged downward");
    CHECK(k_low == 0, "near-zero acceptance halts drafting at K=0");

    // Verify unbiased geometric-prefix calibration at true rho=0.80, K=6 (E[acc]/E[min(acc+1,K)] == 0.80)
    {
        StoppingLawConfig ucfg;
        ucfg.max_draft_k = 6;
        ucfg.initial_rho_hat = 0.50f;
        ucfg.ema_alpha = 0.05f;
        EmpiricalStoppingLaw ulaw(ucfg);
        uint64_t rng = 0x55aa123456789abcull;
        for (int cyc = 0; cyc < 500; ++cyc) {
            uint32_t acc = 0;
            for (uint32_t s = 0; s < 6; ++s) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const double u = static_cast<double>((rng * 0x2545F4914F6CDD1Dull) >> 11) * (1.0 / 9007199254740992.0);
                if (u < 0.80) ++acc;
                else break;
            }
            ulaw.observe_cycle(6, acc, 4.2, 18.0, 4, 100000);
        }
        std::printf("  unbiased rho calibration at true=0.80 (K=6): rho_hat=%.4f\n", ulaw.rho_hat());
        CHECK(std::fabs(ulaw.rho_hat() - 0.80f) < 0.08f, "unbiased Bernoulli estimator tracks true rho=0.80");
    }

    // Empty-Intersection Guard routing
    GrammarMaskResult normal_mask;
    normal_mask.allowed_count = 120;
    normal_mask.top32k_allowed_count = 50;
    normal_mask.bypass_to_full_vocab = false;
    CHECK(select_draft_head_route(true, true, &normal_mask) == DraftHeadRoute::Top32kHead,
          "non-empty Top-32k intersection uses Top32kHead");

    GrammarMaskResult empty_top32k_mask;
    empty_top32k_mask.allowed_count = 7;
    empty_top32k_mask.top32k_allowed_count = 0;
    empty_top32k_mask.bypass_to_full_vocab = true;
    CHECK(select_draft_head_route(true, true, &empty_top32k_mask) == DraftHeadRoute::Full201kBypass,
          "empty Top-32k intersection bypasses cleanly to Full201kBypass");
    CHECK(select_draft_head_route(true, false, &empty_top32k_mask) == DraftHeadRoute::HaltZeroDraft,
          "empty Top-32k intersection without full bypass halts at K_eff=0 (zero NaN)");

    GrammarMaskResult impossible_mask;
    impossible_mask.allowed_count = 0;
    impossible_mask.top32k_allowed_count = 0;
    CHECK(select_draft_head_route(true, true, &impossible_mask) == DraftHeadRoute::HaltZeroDraft,
          "zero allowed tokens halts cleanly");

    // #88 item 3: DSpark [4, M, 2304] tap_stride / tap_tok_offset packing & bounds validation
    {
        auto eq_zero = DSparkDraftLoop::resolve_tap_layout_params(2, 0, 0);
        CHECK(eq_zero && eq_zero->first == 0u && eq_zero->second == 0u, "M==B default packs {0, 0}");
        auto eq_mb = DSparkDraftLoop::resolve_tap_layout_params(2, 2, 0);
        CHECK(eq_mb && eq_mb->first == 0u && eq_mb->second == 0u, "explicit M==B, offset=0 packs {0, 0}");
        auto post_prefill = DSparkDraftLoop::resolve_tap_layout_params(2, 64, 62);
        CHECK(post_prefill && post_prefill->first == 64u && post_prefill->second == 62u,
              "M=64, B=2, offset=62 packs {64, 62}");
        auto oob = DSparkDraftLoop::resolve_tap_layout_params(2, 64, 63);
        CHECK(!oob && oob.error().code == ErrorCode::InvalidArgument,
              "offset + B > stride rejected with InvalidArgument");
    }
}

void test_speculative_rejection_sampling_parity() {
    std::printf("[TEST] SpeculativeRejectionSampler greedy & stochastic parity...\n");

    // 1. Greedy verification + vocab padding guard (>= 200,058 ignored)
    {
        constexpr uint32_t kStride = 16;
        constexpr uint32_t kValid = 12; // Simulate padding at [12..15]
        std::vector<float> logits(4 * kStride, -10.0f);
        // Row 0 -> argmax 3 (even though padded index 14 has huge +100.0f!)
        logits[0 * kStride + 3] = 5.0f;
        logits[0 * kStride + 14] = 100.0f;
        // Row 1 -> argmax 7
        logits[1 * kStride + 7] = 4.0f;
        // Row 2 -> argmax 2 (draft predicts 9 -> reject at k=2)
        logits[2 * kStride + 2] = 6.0f;
        logits[2 * kStride + 9] = 1.0f;
        // Row 3 -> bonus 5
        logits[3 * kStride + 5] = 8.0f;

        std::array<TokenId, 3> draft_mismatch = {3, 7, 9};
        auto out1 = SpeculativeRejectionSampler::verify_greedy(draft_mismatch, logits, kStride, kValid);
        CHECK(out1.num_draft_accepted == 2 && !out1.all_draft_accepted, "greedy rejects at k=2");
        CHECK(out1.emitted_tokens.size() == 3 && out1.emitted_tokens[0] == 3 &&
                  out1.emitted_tokens[1] == 7 && out1.emitted_tokens[2] == 2,
              "greedy emits accepted prefix + target correction (ignoring padded idx 14)");

        std::array<TokenId, 3> draft_match = {3, 7, 2};
        auto out2 = SpeculativeRejectionSampler::verify_greedy(draft_match, logits, kStride, kValid);
        CHECK(out2.num_draft_accepted == 3 && out2.all_draft_accepted, "greedy accepts all 3");
        CHECK(out2.emitted_tokens.size() == 4 && out2.emitted_tokens[3] == 5, "greedy emits bonus token");
    }

    // 2. Stochastic Leviathan/Chen rejection sampling statistical distribution parity check
    {
        constexpr uint32_t V = 6;
        // Target distribution p vs deliberately skewed draft distribution q
        const std::vector<float> target_logits = {1.2f, 0.5f, -0.3f, 2.0f, 0.1f, -0.8f};
        const std::vector<float> draft_logits  = {0.1f, 1.8f, 0.9f,  0.4f, -0.5f, 1.1f};

        SamplingParams sp;
        sp.temperature = 1.0f;

        std::vector<float> p_true, q_draft;
        SpeculativeRejectionSampler::logits_to_probs(target_logits, sp, p_true, V);
        SpeculativeRejectionSampler::logits_to_probs(draft_logits, sp, q_draft, V);

        // Two-row target buffer (row 0 verifies draft[0], row 1 is bonus)
        std::vector<float> flat_target(2 * V, 0.0f);
        for (uint32_t i = 0; i < V; ++i) {
            flat_target[i] = target_logits[i];
            flat_target[V + i] = target_logits[i];
        }

        constexpr int kTrials = 20000;
        std::array<int, V> counts{};
        uint64_t rng_draft = 0x123456789abcdef0ull;
        uint64_t rng_verify = 0xfedcba9876543210ull;

        for (int t = 0; t < kTrials; ++t) {
            TokenId x = SpeculativeRejectionSampler::sample_from_probs(q_draft, rng_draft);
            std::array<TokenId, 1> d_toks = {x};
            std::array<std::vector<float>, 1> d_probs = {q_draft};
            auto vo = SpeculativeRejectionSampler::verify_stochastic(
                d_toks, d_probs, flat_target, V, sp, rng_verify, V);
            CHECK(!vo.emitted_tokens.empty(), "stochastic verify emitted >=1 token");
            if (!vo.emitted_tokens.empty()) {
                const TokenId tok0 = vo.emitted_tokens[0];
                if (tok0 >= 0 && static_cast<uint32_t>(tok0) < V) {
                    ++counts[static_cast<size_t>(tok0)];
                }
            }
        }

        double l1_err = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            const double emp = static_cast<double>(counts[i]) / static_cast<double>(kTrials);
            l1_err += std::fabs(emp - static_cast<double>(p_true[i]));
        }
        std::printf("  Stochastic rejection sampling L1 error vs exact target (20k draws): %.5f\n", l1_err);
        CHECK(l1_err < 0.03, "stochastic speculative sampling matches exact K=0 target distribution");

        // Negative draft token ID must ALWAYS be rejected (never aliased to token 0!)
        std::array<TokenId, 1> neg_draft = {-1};
        std::array<std::vector<float>, 1> d_probs = {q_draft};
        auto neg_vo = SpeculativeRejectionSampler::verify_stochastic(
            neg_draft, d_probs, flat_target, V, sp, rng_verify, V);
        CHECK(neg_vo.num_draft_accepted == 0 && !neg_vo.all_draft_accepted,
              "negative draft token ID is never falsely accepted");
        CHECK(!neg_vo.emitted_tokens.empty() && neg_vo.emitted_tokens[0] >= 0,
              "negative draft token resamples a valid non-negative target token");
    }
}

void test_live_gpu_pipeline_if_available() {
    std::printf("[TEST] Live GPU PipelineRegistry + TargetGraph + DSparkDraftLoop...\n");
    auto dev_res = Metal4Device::create_default();
    if (!dev_res) {
        if (dev_res.error().code == ErrorCode::DeviceUnavailable) {
            std::printf("  [SKIP GPU] %s\n", dev_res.error().message.c_str());
            return;
        }
        CHECK(false, dev_res.error().message.c_str());
        return;
    }

    auto& dev = *dev_res;
    auto q = dev.create_command_queue("test_engine_q");
    auto rs = dev.create_residency_set(16, "test_engine_rs");
    CHECK(q && rs, "create queue & residency set");
    if (!q || !rs) return;

    const char* mini_safe = R"MSL(
#include <metal_stdlib>
using namespace metal;
#ifdef SAFE_MATH_BUILD
#pragma STDC FP_CONTRACT OFF
#endif
kernel void inkling_embed_lookup_norm(device const void* a [[buffer(0)]]) { (void)a; }
)MSL";
    const char* mini_gemm = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void inkling_lm_head_int8g64(device const void* a [[buffer(0)]]) { (void)a; }
)MSL";

    PipelineRegistryConfig rcfg;
    rcfg.allow_partial_shaders = true;
    rcfg.archive_cache_dir = std::filesystem::temp_directory_path() / "octoling_engine_test_cache";
    auto reg = PipelineRegistry::compile_from_sources(dev, mini_safe, mini_gemm, rcfg);
    CHECK(reg.has_value(), reg ? "ok" : reg.error().message.c_str());
    if (!reg) return;

    CHECK(reg->has(KernelId::EmbedLookupNorm), "safe kernel compiled");
    CHECK(reg->has(KernelId::LmHeadInt8G64), "gemm kernel compiled");

    TargetGraphConfig tcfg;
    tcfg.max_chunk_tokens = 256;
    tcfg.max_logit_rows = 16;
    tcfg.max_loop_passes = 3;
    auto tg = TargetGraph::create(dev, *q, *reg, tcfg, &*rs);
    CHECK(tg.has_value(), tg ? "ok" : tg.error().message.c_str());

    DSparkLoopConfig dcfg;
    dcfg.max_batch_seqs = 4;
    auto dl = DSparkDraftLoop::create(dev, *reg, dcfg, &*rs);
    CHECK(dl.has_value(), dl ? "ok" : dl.error().message.c_str());

    if (dl) {
        std::array<DSparkSequenceInput, 1> seqs = {DSparkSequenceInput{.seq_id = 0, .max_gamma = 4}};
        auto bad = dl->draft_batch(4, 0, nullptr, 0, seqs);
        CHECK(!bad && bad.error().code == ErrorCode::Unsupported, "DSpark rejects N=4 at runtime");
    }

    // End-to-end compilation of ALL real shaders/{common,safe,attention,gemm}/*.metal
    // into Safe + GEMM Metal 4.1 libraries + MTL4Archive cold/warm disk cache!
    std::filesystem::path shader_root;
    for (const auto& cand : {std::filesystem::path("shaders"),
                             std::filesystem::path("../shaders"),
                             std::filesystem::path("../../shaders"),
                             std::filesystem::path("../../../shaders")}) {
        std::error_code sec;
        if (std::filesystem::exists(cand / "safe" / "inkling_safe.metal", sec) &&
            std::filesystem::exists(cand / "gemm" / "inkling_dspark.metal", sec)) {
            shader_root = std::filesystem::weakly_canonical(cand, sec);
            break;
        }
    }
    if (!shader_root.empty()) {
        const auto full_cache = std::filesystem::temp_directory_path() / "octoling_full_shader_cache";
        std::error_code rm_ec;
        std::filesystem::remove_all(full_cache, rm_ec);

        PipelineRegistryConfig fcfg;
        fcfg.shader_root = shader_root;
        fcfg.archive_cache_dir = full_cache;
        fcfg.profile = PrecisionProfile::TurboSafe;
        fcfg.enable_arena3_int8_mirror = true;
        fcfg.enable_dspark = true;
        fcfg.allow_partial_shaders = false;

        const auto t0 = std::chrono::steady_clock::now();
        auto full_cold = PipelineRegistry::compile_from_directory(dev, fcfg);
        const auto t1 = std::chrono::steady_clock::now();
        const double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        CHECK(full_cold.has_value(), full_cold ? "full shader cold compile ok" : full_cold.error().message.c_str());
        if (full_cold) {
            constexpr size_t kTotalKernels = static_cast<size_t>(KernelId::Count);
            CHECK(full_cold->compiled_count() == kTotalKernels, "all PipelineRegistry kernels compiled");
            CHECK(full_cold->missing_kernels().empty(), "0 missing shader entry points");

            size_t max_tgem = 0;
            std::string max_tgem_name;
            for (size_t i = 0; i < kTotalKernels; ++i) {
                const auto kid = static_cast<KernelId>(i);
                const auto* pso = full_cold->find(kid);
                CHECK(pso != nullptr && pso->valid(), kernel_spec(kid).function_name);
                if (pso && pso->static_threadgroup_memory_length() > max_tgem) {
                    max_tgem = pso->static_threadgroup_memory_length();
                    max_tgem_name = pso->label();
                }
            }
            CHECK(max_tgem <= 32768, "all kernels static TGEM <= 32 KiB");

            size_t archive_files = 0;
            size_t archive_bytes = 0;
            std::error_code it_ec;
            if (std::filesystem::exists(full_cache, it_ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(full_cache, it_ec)) {
                    if (entry.path().extension() == ".mtl4archive") {
                        ++archive_files;
                        archive_bytes += entry.file_size(it_ec);
                    }
                }
            }
            CHECK(archive_files >= 2 && archive_bytes > 0, "Safe + GEMM .mtl4archive files flushed to disk");

            const auto t2 = std::chrono::steady_clock::now();
            auto full_warm = PipelineRegistry::compile_from_directory(dev, fcfg);
            const auto t3 = std::chrono::steady_clock::now();
            const double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
            CHECK(full_warm.has_value(), full_warm ? "full shader warm archive compile ok" : full_warm.error().message.c_str());
            if (full_warm) {
                CHECK(full_warm->compiled_count() == kTotalKernels, "all kernels loaded on warm archive pass");
            }

            std::printf("  Full real shaders compiled: %zu/%zu kernels (safe=MSL4.%d gemm=MSL4.%d, maxTGEM=%zu B [%s])\n",
                        full_cold->compiled_count(), kTotalKernels,
                        full_cold->safe_msl_version() == LanguageVersion::MSL_4_1 ? 1 : 0,
                        full_cold->gemm_msl_version() == LanguageVersion::MSL_4_1 ? 1 : 0,
                        max_tgem, max_tgem_name.c_str());
            std::printf("  MTL4Archive cache: %zu files (%zu B), cold=%.1f ms, warm=%.1f ms\n",
                        archive_files, archive_bytes, cold_ms, warm_ms);
        }

        std::filesystem::remove_all(full_cache, rm_ec);
    } else {
        std::printf("  [WARN] shaders/ directory not found from cwd; skipping full shader compile check\n");
    }

    std::error_code ec;
    std::filesystem::remove_all(rcfg.archive_cache_dir, ec);
}

} // namespace

int main() {
    test_visit_schedules_and_varloop();
    test_scratchpad_budget_enforcement();
    test_target_dispatch_planner();
    test_stopping_law_and_empty_intersection();
    test_speculative_rejection_sampling_parity();
    test_live_gpu_pipeline_if_available();

    if (g_failures == 0) {
        std::printf("ALL TARGET GRAPH & DSPARK TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "TARGET GRAPH TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
