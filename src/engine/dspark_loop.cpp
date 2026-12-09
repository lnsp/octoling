#include "octoling/dspark_loop.hpp"
#include "octoling/ink5_gpu_defs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace octoling {

namespace {

inline uint64_t xorshift64star(uint64_t& s) noexcept {
    if (s == 0) s = 0x9e3779b97f4a7c15ull;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}

inline double next_u01(uint64_t& s) noexcept {
    // 53-bit uniform in [0, 1)
    return static_cast<double>(xorshift64star(s) >> 11) * (1.0 / 9007199254740992.0);
}

// Self-contained full-vocab mask helper (keeps octoling_engine link-independent of frontend)
void mask_full_logits_inplace(
    std::span<float> logits,
    const GrammarMaskResult& mask,
    uint32_t valid_vocab_end) noexcept
{
    const size_t lim = std::min<size_t>(logits.size(), valid_vocab_end);
    for (size_t id = 0; id < lim; ++id) {
        const size_t w = id >> 6;
        const uint64_t bit = 1ull << (id & 63u);
        if (w >= mask.bitmask.size() || (mask.bitmask[w] & bit) == 0) {
            logits[id] = -std::numeric_limits<float>::infinity();
        }
    }
    for (size_t id = lim; id < logits.size(); ++id) {
        logits[id] = -std::numeric_limits<float>::infinity();
    }
}

bool mask_top32k_logits_safe_inplace(
    std::span<float> top32k_logits,
    const GrammarMaskResult& mask,
    const Top32kTable& top32k) noexcept
{
    if (mask.bypass_to_full_vocab || mask.top32k_allowed_count == 0) {
        return false; // Refuse to create all -inf logits (zero NaN guarantee)
    }
    const size_t n = std::min<size_t>(top32k_logits.size(), top32k.compact_to_full.size());
    for (size_t i = 0; i < n; ++i) {
        const TokenId vocab_id = static_cast<TokenId>(top32k.compact_to_full[i]);
        if (!mask.is_allowed(vocab_id)) {
            top32k_logits[i] = -std::numeric_limits<float>::infinity();
        }
    }
    return true;
}

constexpr size_t   kDSparkParamsRegionBytes    = 4096;    // Up to 64 x 64 B DSparkLayerParams (128 B aligned)
constexpr size_t   kDSparkMetaBytes            = 256;     // DSparkSeqMetaBlock
constexpr size_t   kDSparkSeqWorkBytes         = 72192;   // Per-seq legacy/shared scratchpad
constexpr uint32_t kDSparkBlk8PickedOff        = 315392u; // [8] int32 picked_toks offset inside per-seq Block-8 slab
constexpr uint32_t kDSparkBlk8SeqBytes         = 315520u; // Per-seq Block-8 parallel DFlare slab (~308.1 KiB, 128 B aligned)
constexpr uint32_t kDSparkFactoredVocabStride  = 200064u; // ceil(200058 / 128) * 128 = 1563 * 128 (aligned for U_256 & base_logits)

struct alignas(16) DSparkLayerParamsHost {
    uint32_t batch_size;
    uint32_t step_k;
    uint32_t layer_idx;
    uint32_t logits_stride;
    uint32_t need_full_201k;
    uint32_t reserved[3]; // reserved[0] = subphase (mlp:0/1/2, markov:0/1/2), [1]=tap_stride, [2]=tap_offset
    uint64_t va_kv_base;
    uint64_t va_rnn_state;
    uint64_t reserved_va[2]; // reserved_va[0] = va_blk8_base
};
static_assert(sizeof(DSparkLayerParamsHost) == 64);

struct alignas(16) DSparkSeqMetaBlockHost {
    uint32_t seq_pos[16];
    uint32_t ctx_len[16];
    int32_t  cur_tok[16];
    uint32_t has_grammar_mask[16];
};
static_assert(sizeof(DSparkSeqMetaBlockHost) == 256);

} // namespace

// -----------------------------------------------------------------------------
// EmpiricalThroughputStoppingLaw (Pillar 3)
// -----------------------------------------------------------------------------
EmpiricalStoppingLaw::EmpiricalStoppingLaw(StoppingLawConfig cfg) noexcept
    : cfg_(cfg),
      rho_hat_(std::clamp(cfg.initial_rho_hat, 0.0f, 0.995f)),
      ema_accepted_(static_cast<double>(std::clamp(cfg.initial_rho_hat, 0.0f, 0.995f))),
      ema_tested_(1.0),
      est_draft_fixed_ms_(cfg.draft_fixed_ms_b1),
      est_draft_step_ms_(cfg.draft_step_ms_b1),
      est_verify_base_ms_(cfg.verify_base_ms_b1) {}

double EmpiricalStoppingLaw::expected_accepted(uint32_t k) const noexcept {
    if (k == 0) return 0.0;
    const double rho = static_cast<double>(rho_hat_);
    if (rho <= 1e-9) return 0.0;
    if (std::fabs(1.0 - rho) < 1e-6) return static_cast<double>(k);
    return rho * (1.0 - std::pow(rho, static_cast<double>(k))) / (1.0 - rho);
}

double EmpiricalStoppingLaw::predict_draft_ms(
    uint32_t k,
    uint32_t batch_size,
    uint32_t /*context_len*/) const noexcept
{
    if (k == 0) return 0.0;
    const uint32_t b = std::max(1u, batch_size);
    const uint32_t slots = std::max(1u, cfg_.draft_base_logit_slots);
    const uint32_t lm_passes = (k + slots - 1u) / slots;
    const double marginal = est_draft_step_ms_ + static_cast<double>(b - 1u) * cfg_.draft_step_ms_per_seq;
    return static_cast<double>(lm_passes) * est_draft_fixed_ms_ + static_cast<double>(k) * marginal;
}

double EmpiricalStoppingLaw::predict_verify_ms(
    uint32_t verify_tokens,
    uint32_t batch_size,
    uint32_t context_len) const noexcept
{
    const uint32_t b = std::max(1u, batch_size);
    const uint32_t m = std::max(1u, verify_tokens);
    double scale = 1.0;
    if (m >= 2u) {
        const double extra_groups8 = 15.0 * (1.0 - std::pow(0.9375, static_cast<double>(m - 1u)));
        scale += cfg_.verify_m2_jump_ratio + cfg_.verify_moe8_cost_ratio * extra_groups8;
    }
    const double ctx_term = (static_cast<double>(context_len) / 100000.0) * cfg_.kv_ms_per_100k_ctx;
    const double batch_term = static_cast<double>(b - 1u) * 0.65;
    return est_verify_base_ms_ * scale + ctx_term + batch_term;
}

double EmpiricalStoppingLaw::predicted_throughput_tok_s(
    uint32_t k,
    uint32_t batch_size,
    uint32_t context_len) const noexcept
{
    const double numer = 1.0 + expected_accepted(k);
    const double denom_ms = predict_draft_ms(k, batch_size, context_len) +
                            predict_verify_ms(k + 1u, batch_size, context_len);
    if (denom_ms <= 1e-9) return 0.0;
    return 1000.0 * numer / denom_ms;
}

bool EmpiricalStoppingLaw::should_continue_drafting(
    uint32_t current_k,
    uint32_t batch_size,
    uint32_t context_len,
    bool grammar_active) const noexcept
{
    if (current_k >= cfg_.max_draft_k) return false;
    if (current_k == 0u) return optimal_k(batch_size, context_len, grammar_active) > 0u;
    const double cur_tps = predicted_throughput_tok_s(current_k, batch_size, context_len);
    const double next_tps = predicted_throughput_tok_s(current_k + 1u, batch_size, context_len);
    return next_tps > cur_tps;
}

uint32_t EmpiricalStoppingLaw::optimal_k(
    uint32_t batch_size,
    uint32_t context_len,
    bool /*grammar_active*/) const noexcept
{
    // Global argmax over cand in [0 .. max_draft_k] avoids non-concave k=0 -> k=1 fixed-cost traps.
    uint32_t best_k = 0;
    double best_tps = predicted_throughput_tok_s(0, batch_size, context_len);
    for (uint32_t cand = 1u; cand <= cfg_.max_draft_k; ++cand) {
        const double tps = predicted_throughput_tok_s(cand, batch_size, context_len);
        if (tps > best_tps) {
            best_tps = tps;
            best_k = cand;
        }
    }
    if (best_k > 0u && best_k < cfg_.min_draft_k) {
        best_k = std::min(cfg_.min_draft_k, cfg_.max_draft_k);
    }
    return best_k;
}

bool EmpiricalStoppingLaw::tree_width_2_enabled(bool grammar_active) const noexcept {
    // Pillar 3 hard rule: disable W=2 trees unconditionally when xgrammar is active
    return !grammar_active && cfg_.allow_tree_width_2;
}

void EmpiricalStoppingLaw::observe_cycle(
    uint32_t drafted_tokens,
    uint32_t accepted_tokens,
    double observed_draft_ms,
    double observed_verify_ms,
    uint32_t batch_size,
    uint32_t context_len) noexcept
{
    const double alpha = static_cast<double>(std::clamp(cfg_.ema_alpha, 0.01f, 0.9f));
    const uint32_t b = std::max(1u, batch_size);
    if (drafted_tokens > 0) {
        // Unbiased geometric-prefix Bernoulli estimator:
        // E[accepted] / E[min(accepted + 1, drafted)] == rho identically for any K and rho!
        const uint32_t acc = std::min(accepted_tokens, drafted_tokens);
        const uint32_t tested = std::min(acc + 1u, drafted_tokens);
        ema_accepted_ = (1.0 - alpha) * ema_accepted_ + alpha * static_cast<double>(acc);
        ema_tested_   = (1.0 - alpha) * ema_tested_   + alpha * static_cast<double>(tested);
        const double ratio = (ema_tested_ > 1e-9) ? (ema_accepted_ / ema_tested_) : 0.0;
        rho_hat_ = static_cast<float>(std::clamp(ratio, 0.0, 0.995));

        if (observed_draft_ms > 0.0) {
            const uint32_t slots = std::max(1u, cfg_.draft_base_logit_slots);
            const uint32_t lm_passes = (drafted_tokens + slots - 1u) / slots;
            const double marginal = static_cast<double>(drafted_tokens) *
                (est_draft_step_ms_ + static_cast<double>(b - 1u) * cfg_.draft_step_ms_per_seq);
            const double obs_fixed = std::max(
                0.2, (observed_draft_ms - marginal) / static_cast<double>(lm_passes));
            est_draft_fixed_ms_ = (1.0 - alpha) * est_draft_fixed_ms_ + alpha * obs_fixed;
        }
    }
    if (observed_verify_ms > 0.0) {
        const double ctx_term = (static_cast<double>(context_len) / 100000.0) * cfg_.kv_ms_per_100k_ctx;
        const double batch_term = static_cast<double>(b - 1u) * 0.65;
        const uint32_t m = drafted_tokens + 1u;
        double scale = 1.0;
        if (m >= 2u) {
            const double extra_groups8 = 15.0 * (1.0 - std::pow(0.9375, static_cast<double>(m - 1u)));
            scale += cfg_.verify_m2_jump_ratio + cfg_.verify_moe8_cost_ratio * extra_groups8;
        }
        const double net_ms = std::max(1.0, observed_verify_ms - ctx_term - batch_term);
        const double est_base = std::max(1.0, net_ms / scale);
        est_verify_base_ms_ = (1.0 - alpha) * est_verify_base_ms_ + alpha * est_base;
    }
}

// -----------------------------------------------------------------------------
// SpeculativeRejectionSampler (Exact Greedy & Stochastic Distribution Parity)
// -----------------------------------------------------------------------------
TokenId SpeculativeRejectionSampler::argmax_valid(
    std::span<const float> logits,
    uint32_t valid_vocab_end) noexcept
{
    const size_t n = std::min<size_t>(logits.size(), valid_vocab_end);
    TokenId best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found = false;
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) continue;
        // Strict '>' ensures deterministic lowest-ID tie-breaking
        if (!found || v > best_val) {
            best_val = v;
            best_id = static_cast<TokenId>(i);
            found = true;
        }
    }
    return best_id;
}

void SpeculativeRejectionSampler::logits_to_probs(
    std::span<const float> logits,
    const SamplingParams& params,
    std::vector<float>& out_probs,
    uint32_t valid_vocab_end)
{
    const size_t n = std::min<size_t>(logits.size(), valid_vocab_end);
    out_probs.assign(n, 0.0f);
    if (n == 0) return;

    if (params.temperature <= 0.0f) {
        const TokenId best = argmax_valid(logits, static_cast<uint32_t>(n));
        if (best >= 0 && static_cast<size_t>(best) < n) {
            out_probs[static_cast<size_t>(best)] = 1.0f;
        }
        return;
    }

    const double inv_temp = 1.0 / static_cast<double>(params.temperature);
    double max_v = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float lv = logits[i];
        if (!std::isnan(lv) && lv > -1e30f) {
            const double scaled = static_cast<double>(lv) * inv_temp;
            if (scaled > max_v) max_v = scaled;
        }
    }
    if (!std::isfinite(max_v)) {
        // Defensive zero-NaN fallback: uniform over token 0 (should never happen with Empty-Intersection Guard)
        out_probs[0] = 1.0f;
        return;
    }

    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float lv = logits[i];
        if (std::isnan(lv) || lv <= -1e30f) {
            out_probs[i] = 0.0f;
        } else {
            const double p = std::exp(static_cast<double>(lv) * inv_temp - max_v);
            out_probs[i] = static_cast<float>(p);
            sum += p;
        }
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        out_probs[0] = 1.0f;
        return;
    }
    const double inv_sum = 1.0 / sum;
    for (float& p : out_probs) {
        p = static_cast<float>(static_cast<double>(p) * inv_sum);
    }

    // Optional top-k / top-p truncation
    const bool need_topk = (params.top_k > 0 && params.top_k < n);
    const bool need_topp = (params.top_p > 0.0f && params.top_p < 1.0f);
    if (need_topk || need_topp) {
        std::vector<uint32_t> idx;
        idx.reserve(256);
        for (size_t i = 0; i < n; ++i) {
            if (out_probs[i] > 0.0f) idx.push_back(static_cast<uint32_t>(i));
        }
        std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            if (out_probs[a] != out_probs[b]) return out_probs[a] > out_probs[b];
            return a < b;
        });

        size_t keep = idx.size();
        if (need_topk) {
            keep = std::min<size_t>(keep, params.top_k);
        }
        if (need_topp && keep > 1) {
            double cum = 0.0;
            size_t p_keep = 0;
            for (size_t j = 0; j < keep; ++j) {
                cum += static_cast<double>(out_probs[idx[j]]);
                ++p_keep;
                if (cum >= static_cast<double>(params.top_p)) break;
            }
            keep = std::max<size_t>(1, p_keep);
        }

        double kept_sum = 0.0;
        for (size_t j = 0; j < keep; ++j) kept_sum += static_cast<double>(out_probs[idx[j]]);
        for (size_t j = keep; j < idx.size(); ++j) out_probs[idx[j]] = 0.0f;
        if (kept_sum > 0.0) {
            const double inv_kept = 1.0 / kept_sum;
            for (size_t j = 0; j < keep; ++j) {
                out_probs[idx[j]] = static_cast<float>(static_cast<double>(out_probs[idx[j]]) * inv_kept);
            }
        }
    }
}

TokenId SpeculativeRejectionSampler::sample_from_probs(
    std::span<const float> probs,
    uint64_t& rng_state) noexcept
{
    if (probs.empty()) return 0;
    const double u = next_u01(rng_state);
    double cum = 0.0;
    TokenId last_nonzero = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            last_nonzero = static_cast<TokenId>(i);
            cum += static_cast<double>(probs[i]);
            if (u < cum) return static_cast<TokenId>(i);
        }
    }
    return last_nonzero;
}

VerifyOutcome SpeculativeRejectionSampler::verify_greedy(
    std::span<const TokenId> draft_tokens,
    std::span<const float> target_logits_flat,
    uint32_t vocab_stride,
    uint32_t valid_vocab_end)
{
    VerifyOutcome out;
    const size_t K = draft_tokens.size();
    out.emitted_tokens.reserve(K + 1);

    for (size_t k = 0; k < K; ++k) {
        const size_t off = k * vocab_stride;
        if (off + vocab_stride > target_logits_flat.size()) break;
        const auto row = target_logits_flat.subspan(off, vocab_stride);
        const TokenId target_tok = argmax_valid(row, valid_vocab_end);
        if (target_tok == draft_tokens[k]) {
            out.emitted_tokens.push_back(target_tok);
            ++out.num_draft_accepted;
        } else {
            out.emitted_tokens.push_back(target_tok);
            out.first_rejected_index = static_cast<uint32_t>(k);
            out.all_draft_accepted = false;
            return out;
        }
    }

    // All K draft tokens accepted -> emit bonus token from target row K
    out.all_draft_accepted = true;
    out.first_rejected_index = static_cast<uint32_t>(K);
    const size_t bonus_off = K * vocab_stride;
    if (bonus_off + vocab_stride <= target_logits_flat.size()) {
        const auto bonus_row = target_logits_flat.subspan(bonus_off, vocab_stride);
        out.emitted_tokens.push_back(argmax_valid(bonus_row, valid_vocab_end));
    }
    return out;
}

VerifyOutcome SpeculativeRejectionSampler::verify_stochastic(
    std::span<const TokenId> draft_tokens,
    std::span<const std::vector<float>> draft_probs,
    std::span<const float> target_logits_flat,
    uint32_t vocab_stride,
    const SamplingParams& params,
    uint64_t& rng_state,
    uint32_t valid_vocab_end)
{
    if (params.temperature <= 0.0f) {
        return verify_greedy(draft_tokens, target_logits_flat, vocab_stride, valid_vocab_end);
    }

    VerifyOutcome out;
    const size_t K = draft_tokens.size();
    out.emitted_tokens.reserve(K + 1);

    std::vector<float> p_target;
    std::vector<float> residual;

    for (size_t k = 0; k < K; ++k) {
        const size_t off = k * vocab_stride;
        if (off + vocab_stride > target_logits_flat.size()) break;
        const auto row = target_logits_flat.subspan(off, vocab_stride);
        logits_to_probs(row, params, p_target, valid_vocab_end);

        const TokenId x = draft_tokens[k];
        const bool valid_x = (x >= 0) && (static_cast<size_t>(x) < p_target.size());
        const size_t xu = valid_x ? static_cast<size_t>(x) : 0;
        const float px = valid_x ? p_target[xu] : 0.0f;
        const float qx = (valid_x && k < draft_probs.size() && xu < draft_probs[k].size())
                             ? draft_probs[k][xu]
                             : 0.0f;

        double accept_prob = 0.0;
        if (px <= 0.0f) {
            accept_prob = 0.0;
        } else if (qx <= 0.0f) {
            accept_prob = 1.0;
        } else {
            accept_prob = std::min(1.0, static_cast<double>(px) / static_cast<double>(qx));
        }

        if (next_u01(rng_state) < accept_prob) {
            out.emitted_tokens.push_back(x);
            ++out.num_draft_accepted;
        } else {
            // Resample from norm(max(0, p_target - q_draft))
            residual.resize(p_target.size());
            double r_sum = 0.0;
            for (size_t v = 0; v < p_target.size(); ++v) {
                const float qv = (k < draft_probs.size() && v < draft_probs[k].size())
                                     ? draft_probs[k][v]
                                     : 0.0f;
                const float diff = std::max(0.0f, p_target[v] - qv);
                residual[v] = diff;
                r_sum += static_cast<double>(diff);
            }
            TokenId corrected = 0;
            if (r_sum > 1e-12) {
                const double inv_r = 1.0 / r_sum;
                for (float& rv : residual) {
                    rv = static_cast<float>(static_cast<double>(rv) * inv_r);
                }
                corrected = sample_from_probs(residual, rng_state);
            } else {
                corrected = sample_from_probs(p_target, rng_state);
            }
            out.emitted_tokens.push_back(corrected);
            out.first_rejected_index = static_cast<uint32_t>(k);
            out.all_draft_accepted = false;
            return out;
        }
    }

    // All K draft tokens accepted -> sample bonus token from p_target[K]
    out.all_draft_accepted = true;
    out.first_rejected_index = static_cast<uint32_t>(K);
    const size_t bonus_off = K * vocab_stride;
    if (bonus_off + vocab_stride <= target_logits_flat.size()) {
        const auto bonus_row = target_logits_flat.subspan(bonus_off, vocab_stride);
        logits_to_probs(bonus_row, params, p_target, valid_vocab_end);
        out.emitted_tokens.push_back(sample_from_probs(p_target, rng_state));
    }
    return out;
}

// -----------------------------------------------------------------------------
// Empty-Intersection Guard Draft Head Router
// -----------------------------------------------------------------------------
DraftHeadRoute select_draft_head_route(
    bool use_top32k_head,
    bool allow_full_201k_bypass,
    const GrammarMaskResult* grammar_mask) noexcept
{
    if (grammar_mask != nullptr) {
        if (grammar_mask->allowed_count == 0) {
            return DraftHeadRoute::HaltZeroDraft;
        }
        if (use_top32k_head &&
            (grammar_mask->bypass_to_full_vocab || grammar_mask->top32k_allowed_count == 0)) {
            return allow_full_201k_bypass ? DraftHeadRoute::Full201kBypass : DraftHeadRoute::HaltZeroDraft;
        }
    }
    return use_top32k_head ? DraftHeadRoute::Top32kHead : DraftHeadRoute::Full201kBypass;
}

// -----------------------------------------------------------------------------
// DSparkDraftLoop (N == 3 Locked, Separate Draft Encoder + Queue SharedEvent)
// -----------------------------------------------------------------------------
Status DSparkDraftLoop::validate_loop_count(uint32_t num_passes) noexcept {
    if (num_passes != ModelConfig::default_loop_passes) {
        return make_error(ErrorCode::Unsupported,
                          "DSpark is strictly locked to N == 3 loop passes (got N=" +
                              std::to_string(num_passes) + "); disable DSpark in varloop mode");
    }
    return {};
}

Result<std::pair<uint32_t, uint32_t>> DSparkDraftLoop::resolve_tap_layout_params(
    uint32_t batch_size,
    uint32_t tap_token_stride,
    uint32_t tap_token_offset)
{
    if (batch_size == 0) {
        return make_error(ErrorCode::InvalidArgument, "DSpark batch_size must be >= 1");
    }
    if (tap_token_stride == 0 && tap_token_offset == 0) {
        return std::pair<uint32_t, uint32_t>{0u, 0u};
    }
    const uint32_t effective_stride = (tap_token_stride > 0u) ? tap_token_stride : batch_size;
    if (effective_stride < batch_size || tap_token_offset > effective_stride - batch_size) {
        return make_error(ErrorCode::InvalidArgument,
                          "DSpark tap layout out of bounds: offset=" + std::to_string(tap_token_offset) +
                              " + batch=" + std::to_string(batch_size) +
                              " > stride=" + std::to_string(effective_stride));
    }
    if (effective_stride == batch_size && tap_token_offset == 0u) {
        return std::pair<uint32_t, uint32_t>{0u, 0u};
    }
    return std::pair<uint32_t, uint32_t>{effective_stride, tap_token_offset};
}

Result<DSparkDraftLoop> DSparkDraftLoop::create(
    Metal4Device& device,
    const PipelineRegistry& registry,
    const DSparkLoopConfig& cfg,
    ResidencySet* residency_set)
{
    if (cfg.max_batch_seqs == 0 || cfg.max_batch_seqs > 16) {
        return make_error(ErrorCode::InvalidArgument, "DSparkLoopConfig::max_batch_seqs must be in [1..16]");
    }

    auto q = device.create_command_queue("dspark_draft_queue");
    if (!q) return std::unexpected(q.error());
    auto ring = device.create_command_ring(3, 12, "dspark_ring");
    if (!ring) return std::unexpected(ring.error());
    auto ev = device.create_shared_event("dspark_step_event");
    if (!ev) return std::unexpected(ev.error());
    auto ch = device.create_timestamp_heap(32, "dspark_ts");
    if (!ch) return std::unexpected(ch.error());

    // DFlare 3-layer Block-8 + Markov RNN scratchpad:
    // 4096 B params (up to 64 DSparkLayerParams) + 256 B DSparkSeqMetaBlock +
    // 1 MiB/seq working space (72 KiB shared + 308 KiB Block-8 scratch/seq) + 16 KiB internal RNN state fallback
    const size_t scratch_bytes = align_up(
        kDSparkParamsRegionBytes + kDSparkMetaBytes + size_t(cfg.max_batch_seqs) * (1024ull * 1024ull) + kPageSize,
        kPageSize);
    auto scratch = device.alloc_buffer(scratch_bytes, BufferStorageMode::Shared, true, "dspark_scratch");
    if (!scratch) return std::unexpected(scratch.error());

    // SLC-resident 201k grammar bitmask buffer
    const size_t mask_bytes = align_up(
        size_t(cfg.max_batch_seqs) * kGrammarBitmaskWords * sizeof(uint64_t),
        kPageSize);
    auto mask_buf = device.alloc_buffer(mask_bytes, BufferStorageMode::Shared, true, "dspark_grammar_mask");
    if (!mask_buf) return std::unexpected(mask_buf.error());

    // Draft logits buffer (sized for full 201k bypass so Empty-Intersection Guard never reallocates!)
    const size_t logits_bytes = align_up(
        size_t(cfg.max_batch_seqs) * ModelConfig::padded_vocab_size * sizeof(float),
        kPageSize);
    auto logits_buf = device.alloc_buffer(logits_bytes, BufferStorageMode::Shared, true, "dspark_logits");
    if (!logits_buf) return std::unexpected(logits_buf.error());

    // Exact Rank-256 factored draft head: U_256 = W_unembed @ W_hidden_out [200064, 256] BF16 (97.69 MiB)
    const size_t u256_bytes = align_up(
        size_t(kDSparkFactoredVocabStride) * size_t(MtpConfig::markov_rank) * sizeof(uint16_t),
        kPageSize);
    auto u256_buf = device.alloc_buffer(u256_bytes, BufferStorageMode::Shared, true, "dspark_u256");
    if (!u256_buf) return std::unexpected(u256_buf.error());

    // SLC-resident batched raw base logits: [max_batch_seqs, 7, 200064] FP32 (5.34 MiB @ B=1)
    const size_t base_logits_bytes = align_up(
        size_t(cfg.max_batch_seqs) * size_t(MtpConfig::block_size - 1u) *
            size_t(kDSparkFactoredVocabStride) * sizeof(float),
        kPageSize);
    auto base_logits_buf = device.alloc_buffer(
        base_logits_bytes, BufferStorageMode::Shared, true, "dspark_base_logits");
    if (!base_logits_buf) return std::unexpected(base_logits_buf.error());

    if (residency_set && residency_set->valid()) {
        residency_set->add_buffer(*scratch);
        residency_set->add_buffer(*mask_buf);
        residency_set->add_buffer(*logits_buf);
        residency_set->add_buffer(*u256_buf);
        residency_set->add_buffer(*base_logits_buf);
        residency_set->commit();
        q->add_residency_set(*residency_set);
    }

    DSparkDraftLoop loop;
    loop.cfg_ = cfg;
    loop.stopping_law_ = EmpiricalStoppingLaw(cfg.stopping_law);
    loop.registry_ = &registry;
    loop.draft_queue_ = std::move(*q);
    loop.draft_ring_ = std::move(*ring);
    loop.step_event_ = std::move(*ev);
    loop.counter_heap_ = std::move(*ch);
    loop.draft_scratch_buf_ = std::move(*scratch);
    loop.grammar_mask_buf_ = std::move(*mask_buf);
    loop.draft_logits_buf_ = std::move(*logits_buf);
    loop.u256_buf_ = std::move(*u256_buf);
    loop.base_logits_buf_ = std::move(*base_logits_buf);
    loop.u256_ready_ = false;
    return loop;
}

Result<DSparkBatchResult> DSparkDraftLoop::draft_batch(
    uint32_t num_passes,
    GPUAddress va_target_taps,
    const SharedEvent* target_done_event,
    uint64_t target_done_value,
    std::span<const DSparkSequenceInput> sequences,
    const DSparkGrammarCallback& grammar_cb,
    uint32_t tap_token_stride,
    uint32_t tap_token_offset)
{
    auto lock_st = validate_loop_count(num_passes);
    if (!lock_st) return std::unexpected(lock_st.error());

    if (!registry_ || !draft_queue_.valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "DSparkDraftLoop is not initialized");
    }
    if (sequences.empty() || sequences.size() > cfg_.max_batch_seqs) {
        return make_error(ErrorCode::InvalidArgument, "Invalid DSpark batch sequence count");
    }

    const uint32_t B = static_cast<uint32_t>(sequences.size());
    auto tap_layout_res = resolve_tap_layout_params(B, tap_token_stride, tap_token_offset);
    if (!tap_layout_res) return std::unexpected(tap_layout_res.error());
    const uint32_t packed_tap_stride = tap_layout_res->first;
    const uint32_t packed_tap_offset = tap_layout_res->second;
    // Validate contiguous slab stride if caller supplies explicit per-seq KV/RNN pointers for B > 1
    constexpr uint64_t kDSparkKvSeqBytes = 3ull * 2ull * 1024ull * ModelConfig::kv_dim * sizeof(uint16_t); // 12 MiB/seq
    constexpr uint64_t kDSparkRnnSeqBytes = MtpConfig::markov_rank * sizeof(float); // 1,024 B/seq
    for (uint32_t i = 1; i < B; ++i) {
        if (sequences[0].va_dspark_kv != 0 && sequences[i].va_dspark_kv != 0 &&
            sequences[i].va_dspark_kv != sequences[0].va_dspark_kv + uint64_t(i) * kDSparkKvSeqBytes) {
            return make_error(ErrorCode::InvalidArgument,
                              "DSpark batch requires contiguous 12 MiB/seq va_dspark_kv slab across sequences[0..B-1]");
        }
        if (sequences[0].va_markov_rnn_state != 0 && sequences[i].va_markov_rnn_state != 0 &&
            sequences[i].va_markov_rnn_state != sequences[0].va_markov_rnn_state + uint64_t(i) * kDSparkRnnSeqBytes) {
            return make_error(ErrorCode::InvalidArgument,
                              "DSpark batch requires contiguous 1 KiB/seq va_markov_rnn_state slab across sequences[0..B-1]");
        }
    }
    bool any_grammar = false;
    bool all_greedy = true;
    uint32_t max_gamma = 0;
    uint32_t max_ctx = 0;
    for (const auto& s : sequences) {
        any_grammar = any_grammar || s.grammar_constrained;
        if (s.sampling.temperature > 0.0f) {
            all_greedy = false;
        }
        max_gamma = std::max(max_gamma, s.max_gamma);
        max_ctx = std::max(max_ctx, s.context_len);
    }

    const uint32_t opt_k = std::min<uint32_t>(
        MtpConfig::block_size - 1u,
        std::min(max_gamma, stopping_law_.optimal_k(B, max_ctx, any_grammar)));

    DSparkBatchResult result;
    result.drafts.resize(B);
    result.telemetry.tree_width_2_used = stopping_law_.tree_width_2_enabled(any_grammar);

    std::vector<TokenId> cur_tokens(B);
    std::vector<uint64_t> rng_states(B);
    std::vector<bool> seq_active(B, true);
    for (uint32_t i = 0; i < B; ++i) {
        result.drafts[i].seq_id = sequences[i].seq_id;
        cur_tokens[i] = sequences[i].last_accepted_token;
        rng_states[i] = sequences[i].sampling.seed ^ (uint64_t(sequences[i].seq_pos) << 17);
        if (sequences[i].max_gamma == 0) seq_active[i] = false;
    }

    if (opt_k == 0) {
        return result;
    }

    // Queue-level sync with the 48-visit target encoder (strictly outside target encoder!)
    if (target_done_event && target_done_event->valid()) {
        draft_queue_.wait_for_event(*target_done_event, target_done_value);
    }

    auto* scratch_cpu = static_cast<uint8_t*>(draft_scratch_buf_.contents());
    auto* params_cpu = reinterpret_cast<DSparkLayerParamsHost*>(scratch_cpu);
    const GPUAddress scratch_base_va = draft_scratch_buf_.gpu_address();
    const GPUAddress va_internal_rnn_state =
        scratch_base_va + (draft_scratch_buf_.length() - kPageSize);
    const GPUAddress va_rnn_state =
        (sequences[0].va_markov_rnn_state != 0) ? sequences[0].va_markov_rnn_state : va_internal_rnn_state;
    const GPUAddress va_draft_work = scratch_base_va + kDSparkParamsRegionBytes;
    const size_t blk8_offset = align_up(
        kDSparkParamsRegionBytes + kDSparkMetaBytes + size_t(cfg_.max_batch_seqs) * kDSparkSeqWorkBytes,
        kCachelineSize);
    const GPUAddress va_blk8_base = scratch_base_va + blk8_offset;

    auto encode_block8_dflare = [&](auto& enc, auto* slot) {
        auto dispatch_opt = [&](KernelId kid, Size3D grid, Size3D tg) {
            if (const ComputePipeline* pso = registry_->find(kid)) {
                enc.set_pipeline(*pso);
                enc.dispatch_threadgroups(grid, tg);
            }
        };
        // Tap fusion + h_blk[0] = rms_norm(embed[anchor_tok]) + h_blk[1..7] = mask_embed (5-core parallel!)
        slot->argument_table.set_address(scratch_base_va, 5);
        dispatch_opt(KernelId::DSparkTapFuse, {B, 5u, 1u}, {256, 1, 1});
        enc.barrier(VisibilityOptions::Device);

        // 1 Batched 3-Layer Block-8 DFlare pass (layers 0 & 2 SWA 1024; layer 1 Global; 4x weight reuse!)
        for (uint32_t layer = 0; layer < MtpConfig::n_layers; ++layer) {
            const GPUAddress va_p0 = scratch_base_va + (layer * 3 + 0) * sizeof(DSparkLayerParamsHost);
            const GPUAddress va_p1 = scratch_base_va + (layer * 3 + 1) * sizeof(DSparkLayerParamsHost);
            const GPUAddress va_p2 = scratch_base_va + (layer * 3 + 2) * sizeof(DSparkLayerParamsHost);

            slot->argument_table.set_address(va_p0, 5);
            dispatch_opt(KernelId::DSparkQkvCtx, {56, B, 1}, {128, 1, 1});
            enc.barrier(VisibilityOptions::Device);
            dispatch_opt(KernelId::DSparkAttn,
                         {MtpConfig::block_size * ModelConfig::n_heads, B, 1}, {128, 1, 1});
            enc.barrier(VisibilityOptions::Device);
            dispatch_opt(KernelId::DSparkMlp, {36, 2u * B, 1}, {128, 1, 1});
            enc.barrier(VisibilityOptions::Device);
            slot->argument_table.set_address(va_p1, 5);
            dispatch_opt(KernelId::DSparkMlp, {72, 2u * B, 1}, {128, 1, 1});
            enc.barrier(VisibilityOptions::Device);
            slot->argument_table.set_address(va_p2, 5);
            dispatch_opt(KernelId::DSparkMlp, {36, 2u * B, 1}, {128, 1, 1});
            enc.barrier(VisibilityOptions::Device);
        }
    };

    // Fast Single-CB Path when unconstrained & greedy:
    // Encodes DSparkTapFuse + 3-layer Block-8 DFlare + either:
    //   (a) B == 1 && opt_k >= 2: Exact Rank-256 Factored Draft Head (1 batched base_logits pass + opt_k x U_256 @ latent)
    //   (b) fallback (opt_k == 1 or B > 1): opt_k x (Markov0 -> Markov1 -> DraftHead -> MarkovArgmax)
    // in ONE single MTL4CommandBuffer (1 submit/wait total!), reading picked_toks[0..opt_k-1] from UMA!
    if (!any_grammar && all_greedy) {
        const bool can_use_top32k = cfg_.use_top32k_head && (cfg_.top32k_table != nullptr) && any_grammar;
        const bool need_full_201k = !can_use_top32k;
        const uint32_t logits_stride = need_full_201k ? ModelConfig::padded_vocab_size : MtpConfig::top32k_vocab;
        const bool use_factored_head =
            need_full_201k && (B == 1u) && (opt_k >= 2u) &&
            u256_buf_.valid() && base_logits_buf_.valid() &&
            (cfg_.va_global_descriptor != 0) &&
            registry_->has(KernelId::DSparkFull201kHead);

        // 1-time lazy GPU precompute of U_256 = W_unembed @ W_hidden_out [200064, 256] BF16
        // Runs ONCE before the timed draft CB (excluded from total_draft_gpu_ms!)
        if (use_factored_head && !u256_ready_) {
            auto pre_slot_res = draft_ring_.acquire_and_begin(5000);
            if (!pre_slot_res) return std::unexpected(pre_slot_res.error());
            auto* pre_slot = *pre_slot_res;

            auto pre_enc_res = pre_slot->command_buffer.compute_encoder();
            if (!pre_enc_res) return std::unexpected(pre_enc_res.error());
            auto& pre_enc = *pre_enc_res;

            params_cpu[0] = DSparkLayerParamsHost{
                .batch_size = 1u,
                .step_k = 0u,
                .layer_idx = 0u,
                .logits_stride = kDSparkFactoredVocabStride,
                .need_full_201k = 1u,
                .reserved = {3u, 0u, 0u},
                .va_kv_base = 0u,
                .va_rnn_state = 0u,
                .reserved_va = {0u, u256_buf_.gpu_address()},
            };

            pre_enc.set_argument_table(pre_slot->argument_table);
            pre_slot->argument_table.set_address(cfg_.va_global_descriptor, 0);
            pre_slot->argument_table.set_address(va_target_taps, 1);
            pre_slot->argument_table.set_address(va_draft_work, 2);
            pre_slot->argument_table.set_address(draft_logits_buf_.gpu_address(), 3);
            pre_slot->argument_table.set_address(grammar_mask_buf_.gpu_address(), 4);
            pre_slot->argument_table.set_address(scratch_base_va, 5);

            if (const ComputePipeline* pso = registry_->find(KernelId::DSparkFull201kHead)) {
                pre_enc.set_pipeline(*pso);
                // Grid {128 col-pairs, 1563 vocab-blks, 1}: inner col-pair keeps va_lm_head pinned in 48 MB SLC!
                pre_enc.dispatch_threadgroups(
                    {MtpConfig::markov_rank / 2u, kDSparkFactoredVocabStride / 128u, 1u},
                    {128u, 1u, 1u});
            }
            pre_enc.end_encoding();

            (void)draft_ring_.end_and_submit(draft_queue_, *pre_slot);
            const uint64_t pre_sig = ++next_step_event_val_;
            draft_queue_.signal_event(step_event_, pre_sig);
            if (!step_event_.wait_until_signaled(pre_sig, 10000)) {
                return make_error(ErrorCode::Timeout, "DSpark U_256 one-time precompute timed out on MTLSharedEvent");
            }
            u256_ready_ = true;
        }

        auto slot_res = draft_ring_.acquire_and_begin(5000);
        if (!slot_res) return std::unexpected(slot_res.error());
        auto* slot = *slot_res;

        auto enc_res = slot->command_buffer.compute_encoder();
        if (!enc_res) return std::unexpected(enc_res.error());
        auto& enc = *enc_res;

        enc.write_timestamp(counter_heap_, 0, TimestampGranularity::Relaxed);
        enc.set_argument_table(slot->argument_table);

        // Params [0..8]: 3 DFlare layers x 3 subphases (step_k = 0)
        for (uint32_t layer = 0; layer < MtpConfig::n_layers; ++layer) {
            for (uint32_t sub = 0; sub < 3; ++sub) {
                params_cpu[layer * 3 + sub] = DSparkLayerParamsHost{
                    .batch_size = B,
                    .step_k = 0u,
                    .layer_idx = layer,
                    .logits_stride = logits_stride,
                    .need_full_201k = need_full_201k ? 1u : 0u,
                    .reserved = {sub, packed_tap_stride, packed_tap_offset},
                    .va_kv_base = sequences[0].va_dspark_kv,
                    .va_rnn_state = va_rnn_state,
                    .reserved_va = {va_blk8_base, 0u},
                };
            }
        }
        if (use_factored_head) {
            // Param [9]: Batch RMSNorm of h_blk[1..opt_k] -> draft_h_blk + tilde_h_blk (with ho_b folded)
            params_cpu[9u] = DSparkLayerParamsHost{
                .batch_size = 1u,
                .step_k = opt_k,
                .layer_idx = 0u,
                .logits_stride = kDSparkFactoredVocabStride,
                .need_full_201k = 1u,
                .reserved = {3u, 0u, 0u},
                .va_kv_base = sequences[0].va_dspark_kv,
                .va_rnn_state = va_rnn_state,
                .reserved_va = {va_blk8_base, 0u},
            };
            // Param [10]: Batched 6-slot raw base logits (1 pass of va_lm_head for ALL opt_k <= 6!)
            params_cpu[10u] = DSparkLayerParamsHost{
                .batch_size = 1u,
                .step_k = opt_k,
                .layer_idx = 0u,
                .logits_stride = kDSparkFactoredVocabStride,
                .need_full_201k = 1u,
                .reserved = {1u, 0u, 0u},
                .va_kv_base = sequences[0].va_dspark_kv,
                .va_rnn_state = va_rnn_state,
                .reserved_va = {va_blk8_base, base_logits_buf_.gpu_address()},
            };
            // Params [11 .. 11 + opt_k*3 - 1]: per-step (rnn_proj_prenorm, fused state+U_256 head, argmax)
            const GPUAddress base_logits_va = base_logits_buf_.gpu_address();
            const GPUAddress u256_va = u256_buf_.gpu_address();
            for (uint32_t step = 0; step < opt_k; ++step) {
                const uint32_t base_idx = 11u + step * 3u;
                // +0: Subphase 0 (rnn_proj, layer_idx=1u -> read pre-normed draft_h_blk[step] directly!)
                params_cpu[base_idx + 0u] = DSparkLayerParamsHost{
                    .batch_size = 1u,
                    .step_k = step,
                    .layer_idx = 1u,
                    .logits_stride = logits_stride,
                    .need_full_201k = 1u,
                    .reserved = {0u, packed_tap_stride, packed_tap_offset},
                    .va_kv_base = sequences[0].va_dspark_kv,
                    .va_rnn_state = va_rnn_state,
                    .reserved_va = {va_blk8_base, 0u},
                };
                // +1: Full201kHead Mode 2 (fused state update + Rank-256 U_256 @ tanh(proj_c) + base_logits[step] -> softcap + fused per-TG argmax!)
                params_cpu[base_idx + 1u] = DSparkLayerParamsHost{
                    .batch_size = 1u,
                    .step_k = step,
                    .layer_idx = 0u,
                    .logits_stride = logits_stride,
                    .need_full_201k = 1u,
                    .reserved = {2u, 1u, 0u},
                    .va_kv_base = sequences[0].va_dspark_kv,
                    .va_rnn_state = va_rnn_state,
                    .reserved_va = {
                        u256_va,
                        base_logits_va + uint64_t(step) * uint64_t(kDSparkFactoredVocabStride) * sizeof(float),
                    },
                };
                // +2: Subphase 2 (256-thread GPU argmax over 1,563 per-TG pairs -> updates cur_tok[0] + picked_toks[step])
                params_cpu[base_idx + 2u] = DSparkLayerParamsHost{
                    .batch_size = 1u,
                    .step_k = step,
                    .layer_idx = 0u,
                    .logits_stride = logits_stride,
                    .need_full_201k = 1u,
                    .reserved = {2u, 1u, 0u},
                    .va_kv_base = sequences[0].va_dspark_kv,
                    .va_rnn_state = va_rnn_state,
                    .reserved_va = {va_blk8_base, 0u},
                };
            }
        } else {
            // Params [9 .. 9 + opt_k*3 - 1]: opt_k Markov steps x 3 subphases (0=rnn_proj, 1=state+out, 2=argmax)
            for (uint32_t step = 0; step < opt_k; ++step) {
                for (uint32_t sub = 0; sub < 3; ++sub) {
                    params_cpu[9u + step * 3u + sub] = DSparkLayerParamsHost{
                        .batch_size = B,
                        .step_k = step,
                        .layer_idx = 0u,
                        .logits_stride = logits_stride,
                        .need_full_201k = need_full_201k ? 1u : 0u,
                        .reserved = {sub, 0u, 0u},
                        .va_kv_base = sequences[0].va_dspark_kv,
                        .va_rnn_state = va_rnn_state,
                        .reserved_va = {va_blk8_base, 0u},
                    };
                }
            }
        }

        DSparkSeqMetaBlockHost seq_meta{};
        const uint32_t n_meta = std::min(B, 16u);
        for (uint32_t i = 0; i < n_meta; ++i) {
            seq_meta.seq_pos[i] = sequences[i].seq_pos;
            seq_meta.ctx_len[i] = sequences[i].context_len;
            seq_meta.cur_tok[i] = cur_tokens[i];
            seq_meta.has_grammar_mask[i] = 0u;
        }
        std::memcpy(scratch_cpu + kDSparkParamsRegionBytes, &seq_meta, sizeof(seq_meta));

        for (uint32_t i = 0; i < B; ++i) {
            std::memset(
                scratch_cpu + blk8_offset + size_t(i) * kDSparkBlk8SeqBytes + kDSparkBlk8PickedOff,
                0,
                MtpConfig::block_size * sizeof(int32_t));
        }

        slot->argument_table.set_address(cfg_.va_global_descriptor, 0);
        slot->argument_table.set_address(va_target_taps, 1);
        slot->argument_table.set_address(va_draft_work, 2);
        slot->argument_table.set_address(draft_logits_buf_.gpu_address(), 3);
        slot->argument_table.set_address(grammar_mask_buf_.gpu_address(), 4);
        slot->argument_table.set_address(scratch_base_va, 5);

        auto dispatch_opt = [&](KernelId kid, Size3D grid, Size3D tg) {
            if (const ComputePipeline* pso = registry_->find(kid)) {
                enc.set_pipeline(*pso);
                enc.dispatch_threadgroups(grid, tg);
            }
        };

        encode_block8_dflare(enc, slot);

        if (use_factored_head) {
            // 1. Batch RMSNorm h_blk[1..opt_k] -> draft_h_blk + tilde_h_blk (ho_b folded)
            const GPUAddress va_prep = scratch_base_va + 9u * sizeof(DSparkLayerParamsHost);
            slot->argument_table.set_address(va_prep, 5);
            dispatch_opt(KernelId::DSparkMarkovRnnStep, {opt_k, 1u, 1u}, {256u, 1u, 1u});
            enc.barrier(VisibilityOptions::Device);

            // 2. Batched 4-slot base logits: 1 single pass of va_lm_head across slots 0..opt_k-1 (fast grp4 for opt_k <= 4!)
            const GPUAddress va_base = scratch_base_va + 10u * sizeof(DSparkLayerParamsHost);
            slot->argument_table.set_address(va_base, 5);
            dispatch_opt(KernelId::DSparkFull201kHead,
                         {kDSparkFactoredVocabStride / 128u, (opt_k + 3u) / 4u, 1u},
                         {128u, 1u, 1u});
            enc.barrier(VisibilityOptions::Device);

            // 3. Sequential Rank-256 Markov steps (Subphase 4 fused directly into Mode 2 -> -opt_k disp/barriers!)
            for (uint32_t step = 0; step < opt_k; ++step) {
                const uint32_t base_idx = 11u + step * 3u;
                const GPUAddress va_m0 = scratch_base_va + (base_idx + 0u) * sizeof(DSparkLayerParamsHost);
                const GPUAddress va_h2 = scratch_base_va + (base_idx + 1u) * sizeof(DSparkLayerParamsHost);
                const GPUAddress va_a2 = scratch_base_va + (base_idx + 2u) * sizeof(DSparkLayerParamsHost);

                slot->argument_table.set_address(va_m0, 5);
                dispatch_opt(KernelId::DSparkMarkovRnnStep, {32u, 1u, 1u}, {256u, 1u, 1u});
                enc.barrier(VisibilityOptions::Device);

                slot->argument_table.set_address(va_h2, 5);
                dispatch_opt(KernelId::DSparkFull201kHead,
                             {kDSparkFactoredVocabStride / 128u, 1u, 1u},
                             {128u, 1u, 1u});
                enc.barrier(VisibilityOptions::Device);

                slot->argument_table.set_address(va_a2, 5);
                dispatch_opt(KernelId::DSparkMarkovRnnStep, {1u, 1u, 1u}, {256u, 1u, 1u});
                if (step + 1u < opt_k) {
                    enc.barrier(VisibilityOptions::Device);
                }
            }
        } else {
            // Sequential Markov RNN + Draft Head + GPU Argmax chain inside the same command buffer
            for (uint32_t step = 0; step < opt_k; ++step) {
                const GPUAddress va_m0 = scratch_base_va + (9u + step * 3u + 0u) * sizeof(DSparkLayerParamsHost);
                const GPUAddress va_m1 = scratch_base_va + (9u + step * 3u + 1u) * sizeof(DSparkLayerParamsHost);
                const GPUAddress va_m2 = scratch_base_va + (9u + step * 3u + 2u) * sizeof(DSparkLayerParamsHost);

                slot->argument_table.set_address(va_m0, 5);
                dispatch_opt(KernelId::DSparkMarkovRnnStep, {48, B, 1}, {256, 1, 1});
                enc.barrier(VisibilityOptions::Device);

                slot->argument_table.set_address(va_m1, 5);
                dispatch_opt(KernelId::DSparkMarkovRnnStep, {36, B, 1}, {256, 1, 1});
                enc.barrier(VisibilityOptions::Device);

                if (need_full_201k) {
                    dispatch_opt(KernelId::DSparkFull201kHead,
                                 {ModelConfig::padded_vocab_size / 128, B, 1}, {128, 1, 1});
                } else {
                    dispatch_opt(KernelId::DSparkTop32kHeadW4,
                                 {MtpConfig::top32k_vocab / 128, B, 1}, {128, 1, 1});
                }
                enc.barrier(VisibilityOptions::Device);

                slot->argument_table.set_address(va_m2, 5);
                dispatch_opt(KernelId::DSparkMarkovRnnStep, {B, 1, 1}, {256, 1, 1});
                if (step + 1u < opt_k) {
                    enc.barrier(VisibilityOptions::Device);
                }
            }
        }

        enc.write_timestamp(counter_heap_, 1, TimestampGranularity::Relaxed);
        enc.end_encoding();

        (void)draft_ring_.end_and_submit(draft_queue_, *slot);
        const uint64_t step_sig = ++next_step_event_val_;
        draft_queue_.signal_event(step_event_, step_sig);

        if (!step_event_.wait_until_signaled(step_sig, 5000)) {
            return make_error(ErrorCode::Timeout, "DSpark single-CB block-8 draft timed out on MTLSharedEvent");
        }
        result.draft_done_event_value = step_sig;

        if (auto dt = counter_heap_.resolve_delta_ms(0, 1)) {
            result.telemetry.total_draft_gpu_ms += *dt;
        }
        result.telemetry.steps_executed = opt_k;

        for (uint32_t i = 0; i < B; ++i) {
            if (!seq_active[i]) continue;
            const uint32_t seq_k = std::min(opt_k, sequences[i].max_gamma);
            const auto* picked = reinterpret_cast<const int32_t*>(
                scratch_cpu + blk8_offset + size_t(i) * kDSparkBlk8SeqBytes + kDSparkBlk8PickedOff);
            result.drafts[i].draft_tokens.reserve(seq_k);
            for (uint32_t step = 0; step < seq_k; ++step) {
                result.drafts[i].draft_tokens.push_back(static_cast<TokenId>(picked[step]));
                ++result.telemetry.total_tokens_drafted;
            }
        }
        return result;
    }

    // Multi-step CPU sampling / xgrammar fallback path:
    // Runs Block-8 DFlare ONCE on k == 0, then per-step Markov RNN + Draft Head + queue-level SharedEvent sync!
    for (uint32_t k = 0; k < opt_k; ++k) {
        bool any_active = false;
        for (uint32_t i = 0; i < B; ++i) {
            if (seq_active[i] && k < sequences[i].max_gamma) any_active = true;
            else seq_active[i] = false;
        }
        if (!any_active) break;

        // 1. Evaluate Super Core #1 grammar FSM & Empty-Intersection Guard before launching draft head
        std::vector<GrammarMaskResult> step_masks(B);
        std::vector<bool> has_mask(B, false);
        const bool can_use_top32k = cfg_.use_top32k_head && (cfg_.top32k_table != nullptr) && any_grammar;
        bool need_full_201k = !can_use_top32k;

        const auto gram_t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < B; ++i) {
            if (!seq_active[i]) continue;
            if (sequences[i].grammar_constrained && grammar_cb) {
                step_masks[i] = grammar_cb(i, k, cur_tokens[i]);
                has_mask[i] = true;

                const DraftHeadRoute route = select_draft_head_route(
                    can_use_top32k, cfg_.allow_full_201k_bypass, &step_masks[i]);
                if (route == DraftHeadRoute::HaltZeroDraft) {
                    seq_active[i] = false;
                    result.drafts[i].halted_by_grammar_empty = true;
                } else if (route == DraftHeadRoute::Full201kBypass) {
                    need_full_201k = true;
                    ++result.drafts[i].top32k_bypasses;
                    ++result.telemetry.top32k_bypass_count;
                }

                // Stage bitmask into SLC buffer for GPU-side masking and zero any trailing words
                if (seq_active[i]) {
                    auto* dst_words = static_cast<uint64_t*>(grammar_mask_buf_.contents()) +
                                      size_t(i) * kGrammarBitmaskWords;
                    const size_t copy_w = std::min(step_masks[i].bitmask.size(), kGrammarBitmaskWords);
                    if (copy_w > 0) {
                        std::memcpy(dst_words, step_masks[i].bitmask.data(), copy_w * sizeof(uint64_t));
                    }
                    if (copy_w < kGrammarBitmaskWords) {
                        std::memset(dst_words + copy_w, 0, (kGrammarBitmaskWords - copy_w) * sizeof(uint64_t));
                    }
                }
            }
        }
        const auto gram_t1 = std::chrono::steady_clock::now();
        result.telemetry.total_grammar_cpu_ms +=
            std::chrono::duration<double, std::milli>(gram_t1 - gram_t0).count();

        any_active = false;
        for (bool a : seq_active) any_active = any_active || a;
        if (!any_active) break;

        // 2. Encode Draft Step k on separate MTL4CommandBuffer + MTL4ComputeCommandEncoder
        auto slot_res = draft_ring_.acquire_and_begin(5000);
        if (!slot_res) return std::unexpected(slot_res.error());
        auto* slot = *slot_res;

        auto enc_res = slot->command_buffer.compute_encoder();
        if (!enc_res) return std::unexpected(enc_res.error());
        auto& enc = *enc_res;

        enc.write_timestamp(counter_heap_, 0, TimestampGranularity::Relaxed);
        enc.set_argument_table(slot->argument_table);

        const uint32_t logits_stride = need_full_201k ? ModelConfig::padded_vocab_size : MtpConfig::top32k_vocab;
        const uint32_t num_param_layers = (k == 0u) ? MtpConfig::n_layers : 1u;
        for (uint32_t layer = 0; layer < num_param_layers; ++layer) {
            for (uint32_t sub = 0; sub < 3; ++sub) {
                params_cpu[layer * 3 + sub] = DSparkLayerParamsHost{
                    .batch_size = B,
                    .step_k = k,
                    .layer_idx = layer,
                    .logits_stride = logits_stride,
                    .need_full_201k = need_full_201k ? 1u : 0u,
                    .reserved = {sub, packed_tap_stride, packed_tap_offset},
                    .va_kv_base = sequences[0].va_dspark_kv,
                    .va_rnn_state = va_rnn_state,
                    .reserved_va = {va_blk8_base, 0u},
                };
            }
        }

        DSparkSeqMetaBlockHost seq_meta{};
        const uint32_t n_meta = std::min(B, 16u);
        for (uint32_t i = 0; i < n_meta; ++i) {
            seq_meta.seq_pos[i] = sequences[i].seq_pos;
            seq_meta.ctx_len[i] = sequences[i].context_len;
            seq_meta.cur_tok[i] = cur_tokens[i];
            seq_meta.has_grammar_mask[i] = has_mask[i] ? 1u : 0u;
        }
        std::memcpy(scratch_cpu + kDSparkParamsRegionBytes, &seq_meta, sizeof(seq_meta));

        slot->argument_table.set_address(cfg_.va_global_descriptor, 0);
        slot->argument_table.set_address(va_target_taps, 1);
        slot->argument_table.set_address(va_draft_work, 2);
        slot->argument_table.set_address(draft_logits_buf_.gpu_address(), 3);
        slot->argument_table.set_address(grammar_mask_buf_.gpu_address(), 4);
        slot->argument_table.set_address(scratch_base_va, 5);

        auto dispatch_opt = [&](KernelId kid, Size3D grid, Size3D tg) {
            if (const ComputePipeline* pso = registry_->find(kid)) {
                enc.set_pipeline(*pso);
                enc.dispatch_threadgroups(grid, tg);
            }
        };

        // Run TapFuse + 1 batched 3-layer Block-8 DFlare pass ONCE on k == 0
        if (k == 0u) {
            encode_block8_dflare(enc, slot);
        }

        // Markov RNN head step k (reads h_blk[k + 1]): 2 multi-core subphases
        slot->argument_table.set_address(scratch_base_va + 0 * sizeof(DSparkLayerParamsHost), 5);
        dispatch_opt(KernelId::DSparkMarkovRnnStep, {48, B, 1}, {256, 1, 1});
        enc.barrier(VisibilityOptions::Device);
        slot->argument_table.set_address(scratch_base_va + 1 * sizeof(DSparkLayerParamsHost), 5);
        dispatch_opt(KernelId::DSparkMarkovRnnStep, {36, B, 1}, {256, 1, 1});
        enc.barrier(VisibilityOptions::Device);

        // Top-32k W4 head OR Full-201k Empty-Intersection Bypass
        if (need_full_201k) {
            dispatch_opt(KernelId::DSparkFull201kHead,
                         {ModelConfig::padded_vocab_size / 128, B, 1}, {128, 1, 1});
        } else {
            dispatch_opt(KernelId::DSparkTop32kHeadW4,
                         {MtpConfig::top32k_vocab / 128, B, 1}, {128, 1, 1});
        }

        enc.write_timestamp(counter_heap_, 1, TimestampGranularity::Relaxed);
        enc.end_encoding();

        (void)draft_ring_.end_and_submit(draft_queue_, *slot);
        const uint64_t step_sig = ++next_step_event_val_;
        draft_queue_.signal_event(step_event_, step_sig);

        if (!step_event_.wait_until_signaled(step_sig, 5000)) {
            return make_error(ErrorCode::Timeout, "DSpark draft step timed out on MTLSharedEvent");
        }
        result.draft_done_event_value = step_sig;

        if (auto dt = counter_heap_.resolve_delta_ms(0, 1)) {
            result.telemetry.total_draft_gpu_ms += *dt;
        }

        // 3. CPU-side crash-free mask enforcement & draft token sampling
        float* logits_base = static_cast<float*>(draft_logits_buf_.contents());
        const uint32_t stride = need_full_201k ? ModelConfig::padded_vocab_size : MtpConfig::top32k_vocab;

        for (uint32_t i = 0; i < B; ++i) {
            if (!seq_active[i]) continue;
            std::span<float> row(logits_base + size_t(i) * stride, stride);

            TokenId sampled = 0;
            std::vector<float> probs_full;
            if (!need_full_201k && cfg_.top32k_table != nullptr) {
                if (has_mask[i]) {
                    const bool ok = mask_top32k_logits_safe_inplace(row, step_masks[i], *cfg_.top32k_table);
                    if (!ok) {
                        seq_active[i] = false;
                        result.drafts[i].halted_by_grammar_empty = true;
                        continue;
                    }
                }
                std::vector<float> probs32k;
                SpeculativeRejectionSampler::logits_to_probs(row, sequences[i].sampling, probs32k, MtpConfig::top32k_vocab);
                const TokenId local_idx = (sequences[i].sampling.temperature <= 0.0f)
                                              ? SpeculativeRejectionSampler::argmax_valid(row, MtpConfig::top32k_vocab)
                                              : SpeculativeRejectionSampler::sample_from_probs(probs32k, rng_states[i]);
                sampled = (local_idx >= 0 && static_cast<size_t>(local_idx) < cfg_.top32k_table->compact_to_full.size())
                              ? static_cast<TokenId>(cfg_.top32k_table->compact_to_full[static_cast<size_t>(local_idx)])
                              : 0;
                if (sequences[i].sampling.temperature > 0.0f) {
                    probs_full.assign(ModelConfig::real_vocab_end, 0.0f);
                    const size_t n32 = std::min(probs32k.size(), cfg_.top32k_table->compact_to_full.size());
                    for (size_t j = 0; j < n32; ++j) {
                        const uint32_t vid = cfg_.top32k_table->compact_to_full[j];
                        if (vid < ModelConfig::real_vocab_end) probs_full[vid] = probs32k[j];
                    }
                }
            } else {
                if (has_mask[i]) {
                    mask_full_logits_inplace(row, step_masks[i], ModelConfig::real_vocab_end);
                }
                if (sequences[i].sampling.temperature <= 0.0f) {
                    sampled = SpeculativeRejectionSampler::argmax_valid(row, ModelConfig::real_vocab_end);
                } else {
                    SpeculativeRejectionSampler::logits_to_probs(row, sequences[i].sampling, probs_full, ModelConfig::real_vocab_end);
                    sampled = SpeculativeRejectionSampler::sample_from_probs(probs_full, rng_states[i]);
                }
            }

            result.drafts[i].draft_tokens.push_back(sampled);
            if (!probs_full.empty()) {
                result.drafts[i].draft_probs.push_back(std::move(probs_full));
            }
            cur_tokens[i] = sampled;
            ++result.telemetry.total_tokens_drafted;
        }
        ++result.telemetry.steps_executed;

        // Re-check empirical stopping law before advancing k -> k+1 (respecting min_draft_k)
        if (k + 1u >= stopping_law_.config().min_draft_k &&
            !stopping_law_.should_continue_drafting(k + 1u, B, max_ctx, any_grammar)) {
            break;
        }
    }

    return result;
}

} // namespace octoling
