#include "octoling/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>

namespace octoling {

// -----------------------------------------------------------------------------
// VarloopOscillationGuard
// -----------------------------------------------------------------------------
float VarloopOscillationGuard::compute_delta_cosine(
    std::span<const float> h_prev2,
    std::span<const float> h_prev1,
    std::span<const float> h_curr) noexcept
{
    const size_t n = std::min({h_prev2.size(), h_prev1.size(), h_curr.size()});
    if (n == 0) {
        return 1.0f;
    }

    double dot = 0.0;
    double norm_prev_sq = 0.0;
    double norm_curr_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dp = static_cast<double>(h_prev1[i]) - static_cast<double>(h_prev2[i]);
        const double dc = static_cast<double>(h_curr[i]) - static_cast<double>(h_prev1[i]);
        dot += dc * dp;
        norm_prev_sq += dp * dp;
        norm_curr_sq += dc * dc;
    }

    if (norm_prev_sq <= 1e-24 || norm_curr_sq <= 1e-24) {
        return 1.0f; // Converged fixed point (zero displacement) is not oscillating
    }
    const double denom = std::sqrt(norm_prev_sq) * std::sqrt(norm_curr_sq);
    return static_cast<float>(std::clamp(dot / denom, -1.0, 1.0));
}

OscillationCheckResult VarloopOscillationGuard::evaluate_pass_hiddens(
    uint32_t requested_passes,
    std::span<const std::vector<float>> pass_hiddens,
    uint32_t guard_start_pass,
    float threshold)
{
    OscillationCheckResult res;
    res.safe_effective_passes = VarloopPolicy::clamp_passes(requested_passes);

    // Guard activates strictly above guard_start_pass (default N = 5)
    if (requested_passes <= guard_start_pass || pass_hiddens.size() < 3) {
        res.evaluated = false;
        return res;
    }

    res.evaluated = true;
    const uint32_t max_pass = std::min<uint32_t>(
        requested_passes, static_cast<uint32_t>(pass_hiddens.size()));

    for (uint32_t pass_1based = 3; pass_1based <= max_pass; ++pass_1based) {
        const float rho = compute_delta_cosine(
            pass_hiddens[pass_1based - 3],
            pass_hiddens[pass_1based - 2],
            pass_hiddens[pass_1based - 1]);
        res.pass_rho_osc.push_back(rho);

        if (pass_1based > guard_start_pass) {
            res.min_rho_osc = std::min(res.min_rho_osc, rho);
            if (!res.triggered && rho < threshold) {
                res.triggered = true;
                res.trigger_pass = pass_1based;
                res.safe_effective_passes = std::max(guard_start_pass, pass_1based - 1);
            }
        }
    }
    return res;
}

OscillationCheckResult VarloopOscillationGuard::evaluate_pass_cosines(
    uint32_t requested_passes,
    std::span<const float> pass_delta_cosines,
    uint32_t guard_start_pass,
    float threshold)
{
    OscillationCheckResult res;
    res.safe_effective_passes = VarloopPolicy::clamp_passes(requested_passes);

    if (requested_passes <= guard_start_pass || pass_delta_cosines.empty()) {
        res.evaluated = false;
        return res;
    }

    res.evaluated = true;
    res.pass_rho_osc.assign(pass_delta_cosines.begin(), pass_delta_cosines.end());

    const bool one_to_one = (pass_delta_cosines.size() >= requested_passes);
    const uint32_t first_pass_1based = one_to_one ? 1u : 3u;

    for (size_t idx = 0; idx < pass_delta_cosines.size(); ++idx) {
        const uint32_t pass_1based = first_pass_1based + static_cast<uint32_t>(idx);
        if (pass_1based > requested_passes) break;
        if (pass_1based > guard_start_pass) {
            const float rho = pass_delta_cosines[idx];
            res.min_rho_osc = std::min(res.min_rho_osc, rho);
            if (!res.triggered && rho < threshold) {
                res.triggered = true;
                res.trigger_pass = pass_1based;
                res.safe_effective_passes = std::max(guard_start_pass, pass_1based - 1);
            }
        }
    }
    return res;
}

// -----------------------------------------------------------------------------
// Frontend GrammarMatcher Adapter (linked automatically when octoling_frontend exists)
// -----------------------------------------------------------------------------
#if defined(OCTOLING_HAS_FRONTEND)
namespace {

class FrontendGrammarSession final : public GrammarSession {
public:
    explicit FrontendGrammarSession(std::shared_ptr<const CompiledGrammar> compiled)
        : matcher_(std::move(compiled)) {}

    GrammarMaskResult compute_mask(const Top32kTable* top32k) const override {
        return matcher_.compute_mask(top32k);
    }

    bool accept_token(TokenId id) override {
        return matcher_.accept_token(id);
    }

    bool rollback(size_t num_tokens) override {
        return matcher_.rollback(num_tokens);
    }

    size_t step_count() const noexcept override {
        return matcher_.step_count();
    }

    bool is_terminated() const noexcept override {
        return matcher_.is_terminated();
    }

private:
    GrammarMatcher matcher_;
};

} // namespace

std::unique_ptr<GrammarSession> make_grammar_session(
    std::shared_ptr<const CompiledGrammar> compiled_grammar)
{
    if (!compiled_grammar) {
        return nullptr;
    }
    return std::make_unique<FrontendGrammarSession>(std::move(compiled_grammar));
}
#else
std::unique_ptr<GrammarSession> make_grammar_session(
    std::shared_ptr<const CompiledGrammar> compiled_grammar)
{
    (void)compiled_grammar;
    return nullptr;
}
#endif

// -----------------------------------------------------------------------------
// SuperCoreGrammarWorker (Dedicated QOS_CLASS_USER_INTERACTIVE Zero-Spin Thread)
// -----------------------------------------------------------------------------
SuperCoreGrammarWorker::SuperCoreGrammarWorker() = default;

SuperCoreGrammarWorker::~SuperCoreGrammarWorker() {
    stop();
}

void SuperCoreGrammarWorker::start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (running_.load(std::memory_order_acquire)) {
        return;
    }
    stop_requested_ = false;
    running_.store(true, std::memory_order_release);
    thread_ = std::thread([this]() { worker_loop(); });
}

void SuperCoreGrammarWorker::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_.load(std::memory_order_acquire)) {
            return;
        }
        stop_requested_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
    running_.store(false, std::memory_order_release);
}

void SuperCoreGrammarWorker::enqueue(std::function<void()> task) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_.load(std::memory_order_acquire)) {
            stop_requested_ = false;
            running_.store(true, std::memory_order_release);
            thread_ = std::thread([this]() { worker_loop(); });
        }
        queue_.push_back(std::move(task));
    }
    cv_.notify_one();
}

void SuperCoreGrammarWorker::worker_loop() {
    set_current_thread_qos(ThreadQoS::SuperCoreInteractive);

    while (true) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
            if (stop_requested_ && queue_.empty()) {
                return;
            }
            task = std::move(queue_.front());
            queue_.pop_front();
        }
        if (task) {
            task();
        }
    }
}

// -----------------------------------------------------------------------------
// Scheduler Implementation
// -----------------------------------------------------------------------------
Scheduler::Scheduler(
    SchedulerConfig config,
    std::shared_ptr<ExecutionEngine> engine,
    std::shared_ptr<PrefixCacheInterface> prefix_cache,
    std::shared_ptr<VisionEncoderInterface> vision_encoder,
    std::shared_ptr<ThermalCruise> thermal_cruise,
    const Top32kTable* top32k_table,
    SharedEvent* grammar_sync_event)
    : config_(std::move(config)),
      engine_(std::move(engine)),
      prefix_cache_(std::move(prefix_cache)),
      vision_encoder_(std::move(vision_encoder)),
      thermal_cruise_(std::move(thermal_cruise)),
      top32k_table_(top32k_table),
      grammar_sync_event_(grammar_sync_event)
{
    if (config_.max_batch_size == 0) {
        config_.max_batch_size = 1;
    }
    config_.solo_prefill_chunk_size =
        ThermalCruise::clamp_to_valid_chunk(config_.solo_prefill_chunk_size);
    config_.piggyback_chunk_size =
        ThermalCruise::clamp_to_valid_chunk(config_.piggyback_chunk_size);
    config_.varloop.default_passes =
        VarloopPolicy::clamp_passes(config_.varloop.default_passes);
    turn_varloop_passes_.store(config_.varloop.default_passes, std::memory_order_relaxed);

    if (!thermal_cruise_) {
        thermal_cruise_ = std::make_shared<ThermalCruise>(config_.thermal);
    }

    slot_in_use_.assign(config_.max_batch_size, false);
}

Scheduler::~Scheduler() {
    stop(/*flush_nvme_snapshots=*/false);
}

void Scheduler::start() {
    if (running_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    stop_requested_.store(false, std::memory_order_release);
    grammar_worker_.start();
    loop_thread_ = std::thread([this]() { scheduler_loop(); });
}

void Scheduler::stop(bool flush_nvme_snapshots) {
    stop_requested_.store(true, std::memory_order_release);
    if (thermal_cruise_) {
        thermal_cruise_->wake_pacer();
    }
    work_cv_.notify_all();

    if (loop_thread_.joinable()) {
        loop_thread_.join();
    }
    running_.store(false, std::memory_order_release);

    // Collect final cancellation callbacks under lock, then invoke ALL callbacks unlocked!
    std::vector<PendingCallback> callbacks;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& seq : active_seqs_) {
            if (seq) {
                finalize_sequence_locked(*seq, "cancelled", "scheduler stopped", false, callbacks);
            }
        }
        active_seqs_.clear();

        while (!waiting_queue_.empty()) {
            auto queued = std::move(waiting_queue_.front());
            waiting_queue_.pop_front();
            if (queued.req.on_token) {
                ScheduledTokenEvent ev;
                ev.is_final = true;
                ev.finish_reason = "cancelled";
                ev.error_message = "scheduler stopped";
                ev.prompt_tokens = static_cast<uint32_t>(queued.req.prompt_tokens.size());
                callbacks.push_back({queued.seq_id, std::move(queued.req.on_token), std::move(ev)});
            }
            ++total_requests_cancelled_;
        }
    }

    for (auto& cb : callbacks) {
        if (cb.fn) {
            (void)cb.fn(cb.event);
        }
    }

    grammar_worker_.stop();

    if (flush_nvme_snapshots && prefix_cache_) {
        (void)prefix_cache_->flush_nvme_snapshots_sync();
    }
}

uint64_t Scheduler::submit(SchedulerRequest request) {
    // Allocate sequence ID ONCE here and propagate identically into ActiveSequence/Engine/Radix/ViT.
    const uint64_t seq_id = next_seq_id_.fetch_add(1, std::memory_order_relaxed);
    if (request.request_id.empty()) {
        request.request_id = "seq-" + std::to_string(seq_id);
    }
    if (request.stop_token_ids.empty()) {
        request.stop_token_ids.push_back(ModelConfig::eos_token_id);
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++total_requests_submitted_;
        waiting_queue_.push_back(QueuedRequest{seq_id, std::move(request)});
    }
    work_cv_.notify_one();
    return seq_id;
}

Status Scheduler::set_turn_varloop_passes(uint32_t num_passes) {
    if (num_passes < VarloopPolicy::kMinPasses || num_passes > VarloopPolicy::kMaxPasses) {
        return make_error(
            ErrorCode::InvalidArgument,
            "varloop num_passes must be in [1..10], got " + std::to_string(num_passes));
    }
    turn_varloop_passes_.store(num_passes, std::memory_order_release);
    return {};
}

uint32_t Scheduler::turn_varloop_passes() const noexcept {
    return turn_varloop_passes_.load(std::memory_order_acquire);
}

Status Scheduler::flush_nvme_snapshots() {
    if (!prefix_cache_) {
        return {};
    }
    return prefix_cache_->flush_nvme_snapshots_sync();
}

std::optional<uint32_t> Scheduler::allocate_free_slot_locked() {
    for (uint32_t i = 0; i < slot_in_use_.size(); ++i) {
        if (!slot_in_use_[i]) {
            slot_in_use_[i] = true;
            return i;
        }
    }
    return std::nullopt;
}

void Scheduler::release_slot_locked(uint32_t slot_id, uint64_t seq_id) {
    if (prefix_cache_) {
        prefix_cache_->release_sequence(seq_id, slot_id);
    }
    if (engine_) {
        engine_->on_slot_released(slot_id, seq_id);
    }
    if (slot_id < slot_in_use_.size()) {
        slot_in_use_[slot_id] = false;
    }
}

void Scheduler::record_ttft_locked(double ttft_ms) {
    recent_ttft_ms_.push_back(ttft_ms);
    if (recent_ttft_ms_.size() > kMaxTtftWindow) {
        recent_ttft_ms_.pop_front();
    }
}

void Scheduler::finalize_sequence_locked(
    ActiveSequence& seq,
    std::string finish_reason,
    std::string error_message,
    bool save_radix_snapshot,
    std::vector<PendingCallback>& callbacks)
{
    if (save_radix_snapshot && prefix_cache_ && !seq.req.prompt_tokens.empty()) {
        std::vector<TokenId> full_tokens;
        full_tokens.reserve(seq.req.prompt_tokens.size() + seq.generated_tokens.size());
        full_tokens.insert(full_tokens.end(), seq.req.prompt_tokens.begin(), seq.req.prompt_tokens.end());
        full_tokens.insert(full_tokens.end(), seq.generated_tokens.begin(), seq.generated_tokens.end());
        prefix_cache_->insert_and_snapshot(
            seq.seq_id, seq.slot_id, full_tokens, engine_->precision_profile());

        if (config_.enable_async_nvme_persistence) {
            ++completions_since_nvme_flush_;
            if (completions_since_nvme_flush_ >= config_.nvme_snapshot_interval_completions) {
                completions_since_nvme_flush_ = 0;
                prefix_cache_->schedule_async_nvme_snapshot();
            }
        }
    }

    double decode_tps = 0.0;
    if (seq.first_token_recorded && seq.completion_tokens > 0) {
        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - seq.first_token_at).count();
        if (elapsed_s > 1e-6) {
            decode_tps = static_cast<double>(seq.completion_tokens) / elapsed_s;
        }
    }

    if (finish_reason == "cancelled") {
        ++total_requests_cancelled_;
    } else {
        ++total_requests_completed_;
    }

    if (seq.req.on_token) {
        ScheduledTokenEvent ev;
        ev.token_id = -1;
        ev.is_final = true;
        ev.finish_reason = std::move(finish_reason);
        ev.error_message = std::move(error_message);
        ev.prompt_tokens = static_cast<uint32_t>(seq.req.prompt_tokens.size());
        ev.completion_tokens = seq.completion_tokens;
        ev.radix_hit_tokens = seq.radix_hit_tokens;
        ev.effective_varloop_passes = seq.effective_varloop_passes;
        ev.ttft_ms = seq.ttft_ms;
        ev.decode_tok_per_sec = decode_tps;
        callbacks.push_back({seq.seq_id, std::move(seq.req.on_token), std::move(ev)});
    }

    release_slot_locked(seq.slot_id, seq.seq_id);
}

void Scheduler::admit_waiting_locked(std::vector<PendingCallback>& callbacks) {
    while (!waiting_queue_.empty()) {
        auto slot_opt = allocate_free_slot_locked();
        if (!slot_opt.has_value()) {
            break;
        }

        // SRPF admission: when multiple requests wait for a pinned slot, prefer the
        // shortest prompt so small turns don't sit behind a 64K repo ingestion.
        auto best_it = waiting_queue_.begin();
        for (auto it = waiting_queue_.begin(); it != waiting_queue_.end(); ++it) {
            if (it->req.prompt_tokens.size() < best_it->req.prompt_tokens.size()) {
                best_it = it;
            }
        }

        QueuedRequest queued = std::move(*best_it);
        waiting_queue_.erase(best_it);

        const uint32_t slot_id = *slot_opt;
        const uint64_t seq_id = queued.seq_id;

        if (queued.req.prompt_tokens.empty()) {
            slot_in_use_[slot_id] = false;
            if (queued.req.on_token) {
                ScheduledTokenEvent ev;
                ev.is_final = true;
                ev.finish_reason = "error";
                ev.error_message = "prompt_tokens must not be empty";
                callbacks.push_back({seq_id, std::move(queued.req.on_token), std::move(ev)});
            }
            continue;
        }

        auto seq = std::make_unique<ActiveSequence>();
        seq->seq_id = seq_id;
        seq->arrival_order = ++next_arrival_order_;
        seq->slot_id = slot_id;
        seq->phase = SeqPhase::Prefilling;
        seq->req = std::move(queued.req);
        seq->submitted_at = std::chrono::steady_clock::now();

        // Pin 40x SWA rings + 192x SConv states in RAM (zero eviction!)
        if (engine_) {
            engine_->on_slot_allocated(slot_id, seq_id);
        }

        // Enforce varloop policy & hard Pillar 3 / Pillar 5 invariants
        const uint32_t req_n = seq->req.varloop_passes.has_value()
            ? VarloopPolicy::clamp_passes(*seq->req.varloop_passes)
            : turn_varloop_passes_.load(std::memory_order_acquire);
        seq->requested_varloop_passes = req_n;
        seq->effective_varloop_passes = req_n;

        const bool policy_allows_dspark = config_.varloop.dspark_allowed(req_n);
        if (config_.enable_dspark && !policy_allows_dspark) {
            ++varloop_dspark_suppressions_;
        }
        seq->dspark_enabled =
            config_.enable_dspark &&
            policy_allows_dspark &&
            (engine_ && engine_->supports_dspark());
        seq->allow_lazy_backfill = config_.varloop.lazy_backfill_allowed(req_n);

        // Attach GrammarSession (custom mock or real GrammarMatcher from CompiledGrammar)
        if (seq->req.grammar_session) {
            seq->grammar = std::move(seq->req.grammar_session);
        } else if (seq->req.compiled_grammar) {
            seq->grammar = make_grammar_session(seq->req.compiled_grammar);
        }

        // Warm RAM Radix Prefix lookup & Anchor Snapshot restore
        const uint32_t prompt_len = static_cast<uint32_t>(seq->req.prompt_tokens.size());
        if (prefix_cache_ && prompt_len > 1) {
            const RadixLookupResult hit = prefix_cache_->lookup_and_pin(
                seq->seq_id,
                seq->slot_id,
                seq->req.prompt_tokens,
                engine_ ? engine_->precision_profile() : PrecisionProfile::TurboSafe);
            const uint32_t usable_hit = std::min<uint32_t>(hit.matched_tokens, prompt_len - 1);
            seq->prefill_cursor = usable_hit;
            seq->kv_pos = usable_hit;
            seq->radix_hit_tokens = usable_hit;
            radix_hit_tokens_ += usable_hit;
            radix_miss_tokens_ += (prompt_len - usable_hit);
            if (hit.restored_from_anchor && usable_hit > 0) {
                ++radix_anchor_restores_;
            }
        } else {
            radix_miss_tokens_ += prompt_len;
        }
        total_prompt_tokens_ += prompt_len;

        // Concurrent 16-Core ANE ViT dispatch overlapped with GPU text-prefix prefill
        if (!seq->req.images.empty()) {
            for (uint32_t pos = seq->prefill_cursor; pos < prompt_len; ++pos) {
                if (seq->req.prompt_tokens[pos] == ModelConfig::image_token_id) {
                    seq->image_token_positions.push_back(pos);
                }
            }
            if (!seq->image_token_positions.empty() && vision_encoder_) {
                seq->has_vision = true;
                seq->first_image_token_pos = seq->image_token_positions.front();
                seq->vision_future = vision_encoder_->encode_async(seq->seq_id, seq->req.images);
                ++vision_dispatches_;
            }
        }

        active_seqs_.push_back(std::move(seq));
    }
}

void Scheduler::scheduler_loop() {
    set_current_thread_qos(ThreadQoS::SuperCoreInteractive);

    while (!stop_requested_.load(std::memory_order_acquire)) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [this]() {
                return stop_requested_.load(std::memory_order_acquire) ||
                       !waiting_queue_.empty() ||
                       !active_seqs_.empty();
            });
            if (stop_requested_.load(std::memory_order_acquire)) {
                break;
            }
        }

        if (!step_once()) {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait_for(lock, std::chrono::microseconds(200), [this]() {
                return stop_requested_.load(std::memory_order_acquire) || !waiting_queue_.empty();
            });
        }
    }
}

bool Scheduler::step_once() {
    if (!engine_) {
        return false;
    }

    auto dispatch_callbacks_unlocked = [](std::vector<PendingCallback>& cbs) -> std::vector<uint64_t> {
        std::vector<uint64_t> cancelled_ids;
        for (auto& cb : cbs) {
            if (cb.fn) {
                const bool keep_going = cb.fn(cb.event);
                if (!cb.event.is_final && !keep_going) {
                    cancelled_ids.push_back(cb.seq_id);
                }
            }
        }
        cbs.clear();
        return cancelled_ids;
    };

    EngineBatchRequest batch;
    std::vector<uint64_t> batch_prefill_ids;
    std::vector<uint32_t> batch_prefill_chunk_lens;
    std::vector<uint64_t> batch_decode_ids;
    std::unordered_map<uint64_t, ActiveSequence*> seq_by_id;

    struct GrammarPrepItem {
        uint64_t seq_id = 0;
        bool is_prefill = false;
        size_t item_idx = 0;
        GrammarSession* session = nullptr;
    };
    std::vector<GrammarPrepItem> grammar_prep_items;

    // Loop at most twice when the only runnable sequence awaits ANE ViT unlocked
    for (int vision_pass = 0; vision_pass < 2; ++vision_pass) {
        std::vector<PendingCallback> pre_callbacks;
        uint64_t wait_vision_seq_id = 0;
        std::future<Result<VisionEncodeResult>> wait_vision_future;

        batch = EngineBatchRequest{};
        batch_prefill_ids.clear();
        batch_prefill_chunk_lens.clear();
        batch_decode_ids.clear();
        seq_by_id.clear();
        grammar_prep_items.clear();

        {
            std::lock_guard<std::mutex> lock(mutex_);

            // 1. Admit new requests into permanently pinned RAM slots
            admit_waiting_locked(pre_callbacks);

            // 2. Sweep cancelled requests before building the lockstep batch
            for (auto it = active_seqs_.begin(); it != active_seqs_.end();) {
                ActiveSequence& seq = **it;
                if (seq.req.cancel_flag && seq.req.cancel_flag->load(std::memory_order_relaxed)) {
                    finalize_sequence_locked(seq, "cancelled", "", false, pre_callbacks);
                    it = active_seqs_.erase(it);
                } else {
                    ++it;
                }
            }

            if (active_seqs_.empty()) {
                // Unlock before dispatching any error/cancel callbacks
                goto flush_pre_and_return_false;
            }

            // 3. Poll any ready ANE ViT futures non-blockingly
            for (auto it = active_seqs_.begin(); it != active_seqs_.end();) {
                ActiveSequence& seq = **it;
                if (seq.has_vision && !seq.vision_ready && seq.vision_future.valid()) {
                    if (seq.vision_future.wait_for(std::chrono::seconds(0)) ==
                        std::future_status::ready) {
                        auto res = seq.vision_future.get();
                        if (res.has_value()) {
                            seq.vision_result = std::make_shared<VisionEncodeResult>(std::move(*res));
                            seq.vision_ready = true;
                        } else {
                            finalize_sequence_locked(
                                seq, "error", res.error().message, false, pre_callbacks);
                            it = active_seqs_.erase(it);
                            continue;
                        }
                    }
                }
                ++it;
            }

            if (active_seqs_.empty()) {
                goto flush_pre_and_return_false;
            }

            // 4. Fair round-robin phase-barrier grouping by effective_varloop_passes N
            std::set<uint32_t> active_ns;
            for (const auto& s : active_seqs_) {
                active_ns.insert(s->effective_varloop_passes);
            }
            uint32_t chosen_n = *active_ns.begin();
            auto next_it = active_ns.upper_bound(last_served_varloop_n_);
            if (next_it != active_ns.end()) {
                chosen_n = *next_it;
            }
            last_served_varloop_n_ = chosen_n;

            batch.batch_varloop_passes = chosen_n;
            batch.varloop_research_mode = config_.varloop.research_profile_enabled;
            batch.capture_pass_hiddens = (chosen_n > config_.varloop.oscillation_guard_min_pass);
            batch.grammar_sync_event = grammar_sync_event_;

            // 5. Gather ALL active decoding sequences in the chosen N group (lockstep batching!)
            std::vector<ActiveSequence*> candidate_prefills;
            for (auto& s_ptr : active_seqs_) {
                ActiveSequence& seq = *s_ptr;
                seq_by_id[seq.seq_id] = &seq;
                if (seq.effective_varloop_passes != chosen_n) {
                    continue;
                }

                if (seq.phase == SeqPhase::Decoding) {
                    EngineDecodeItem item;
                    item.sequence_id = seq.seq_id;
                    item.slot_id = seq.slot_id;
                    item.kv_pos = seq.kv_pos;
                    item.radix_prefix_len = seq.radix_hit_tokens;
                    item.input_token = seq.last_emitted_token;
                    item.varloop_passes = seq.effective_varloop_passes;

                    const bool dspark_ok =
                        seq.dspark_enabled &&
                        config_.varloop.dspark_allowed(seq.effective_varloop_passes);
                    item.use_dspark = dspark_ok;
                    item.max_draft_tokens = dspark_ok ? std::clamp(config_.dspark_gamma, 1u, 6u) : 0u;
                    item.allow_lazy_backfill =
                        seq.allow_lazy_backfill &&
                        config_.varloop.lazy_backfill_allowed(seq.effective_varloop_passes);

                    item.grammar_constrained = (seq.grammar != nullptr);
                    item.allow_draft_tree = !item.grammar_constrained;
                    item.temperature = seq.req.temperature;
                    item.top_p = seq.req.top_p;
                    item.top_k = seq.req.top_k;
                    item.rng_seed = seq.req.seed.value_or(0x9e3779b97f4a7c15ull ^ seq.seq_id);

                    seq.speculative_grammar_pushed = 0;
                    seq.last_grammar_bypassed = false;

                    const size_t dec_idx = batch.decodes.size();
                    batch.decodes.push_back(std::move(item));
                    batch_decode_ids.push_back(seq.seq_id);

                    if (seq.grammar != nullptr) {
                        grammar_prep_items.push_back({seq.seq_id, false, dec_idx, seq.grammar.get()});
                    }
                } else {
                    candidate_prefills.push_back(&seq);
                }
            }

            // 6. Piggybacked Chunked Prefill (C = 256 multi-agent / 1024 solo) ordered by SRPF
            const bool multi_agent_decoding = !batch.decodes.empty();
            const uint32_t chunk_budget = thermal_cruise_->recommended_prefill_chunk(
                multi_agent_decoding,
                config_.piggyback_chunk_size);
            batch.prefill_chunk_cap = chunk_budget;

            std::vector<ActiveSequence*> runnable_prefills;
            ActiveSequence* blocked_on_vision = nullptr;

            for (ActiveSequence* seq : candidate_prefills) {
                if (seq->has_vision && !seq->vision_ready &&
                    seq->prefill_cursor >= seq->first_image_token_pos) {
                    blocked_on_vision = seq;
                    continue;
                }
                runnable_prefills.push_back(seq);
            }

            // If the ONLY work in this N group is blocked waiting on ANE ViT, move its future
            // out and wait UNLOCKED so submit()/stats()/cancel never stall!
            if (batch.decodes.empty() && runnable_prefills.empty() &&
                blocked_on_vision != nullptr && blocked_on_vision->vision_future.valid() &&
                vision_pass == 0) {
                wait_vision_seq_id = blocked_on_vision->seq_id;
                wait_vision_future = std::move(blocked_on_vision->vision_future);
            } else {
                std::sort(
                    runnable_prefills.begin(),
                    runnable_prefills.end(),
                    [max_def = config_.srpf_max_deferrals](const ActiveSequence* a, const ActiveSequence* b) {
                        const bool a_starved = (max_def > 0 && a->srpf_deferrals >= max_def);
                        const bool b_starved = (max_def > 0 && b->srpf_deferrals >= max_def);
                        if (a_starved != b_starved) {
                            return a_starved;
                        }
                        const size_t rem_a = a->req.prompt_tokens.size() - a->prefill_cursor;
                        const size_t rem_b = b->req.prompt_tokens.size() - b->prefill_cursor;
                        if (rem_a != rem_b) {
                            return rem_a < rem_b;
                        }
                        return a->arrival_order < b->arrival_order;
                    });

                uint32_t budget_left = chunk_budget;
                std::unordered_map<uint64_t, bool> picked_prefill;

                for (ActiveSequence* seq : runnable_prefills) {
                    if (budget_left == 0) {
                        break;
                    }
                    const uint32_t prompt_len = static_cast<uint32_t>(seq->req.prompt_tokens.size());
                    uint32_t remaining = prompt_len - seq->prefill_cursor;
                    uint32_t chunk_len = std::min(remaining, budget_left);

                    bool overlapped_text_prefix = false;
                    if (seq->has_vision && !seq->vision_ready &&
                        seq->prefill_cursor < seq->first_image_token_pos &&
                        seq->prefill_cursor + chunk_len > seq->first_image_token_pos) {
                        chunk_len = seq->first_image_token_pos - seq->prefill_cursor;
                        overlapped_text_prefix = true;
                    } else if (seq->has_vision && !seq->vision_ready &&
                               seq->prefill_cursor + chunk_len <= seq->first_image_token_pos) {
                        overlapped_text_prefix = true;
                    }

                    if (chunk_len == 0) {
                        continue;
                    }

                    EnginePrefillItem item;
                    item.sequence_id = seq->seq_id;
                    item.slot_id = seq->slot_id;
                    item.kv_start_pos = seq->prefill_cursor;
                    item.radix_prefix_len = seq->radix_hit_tokens;
                    item.tokens.assign(
                        seq->req.prompt_tokens.begin() + seq->prefill_cursor,
                        seq->req.prompt_tokens.begin() + seq->prefill_cursor + chunk_len);
                    item.varloop_passes = seq->effective_varloop_passes;
                    item.is_final_chunk = (seq->prefill_cursor + chunk_len == prompt_len);
                    item.allow_lazy_backfill =
                        seq->allow_lazy_backfill &&
                        config_.varloop.lazy_backfill_allowed(seq->effective_varloop_passes);
                    item.grammar_constrained = (item.is_final_chunk && seq->grammar != nullptr);
                    item.temperature = seq->req.temperature;
                    item.top_p = seq->req.top_p;
                    item.top_k = seq->req.top_k;
                    item.rng_seed = seq->req.seed.value_or(0x9e3779b97f4a7c15ull ^ seq->seq_id);

                    if (seq->has_vision && seq->vision_ready && seq->vision_result) {
                        for (uint32_t offset = 0; offset < chunk_len; ++offset) {
                            if (item.tokens[offset] == ModelConfig::image_token_id) {
                                item.image_token_chunk_offsets.push_back(offset);
                            }
                        }
                        if (!item.image_token_chunk_offsets.empty()) {
                            item.has_image_embeddings = true;
                            item.vision_embeddings = seq->vision_result;
                        }
                    }

                    if (overlapped_text_prefix) {
                        vision_overlapped_text_tokens_ += chunk_len;
                    }

                    seq->srpf_deferrals = 0;
                    picked_prefill[seq->seq_id] = true;
                    const size_t pf_idx = batch.prefills.size();
                    batch_prefill_ids.push_back(seq->seq_id);
                    batch_prefill_chunk_lens.push_back(chunk_len);
                    batch.prefills.push_back(std::move(item));
                    if (batch.prefills[pf_idx].grammar_constrained) {
                        grammar_prep_items.push_back({seq->seq_id, true, pf_idx, seq->grammar.get()});
                    }
                    budget_left -= chunk_len;
                }

                for (ActiveSequence* seq : runnable_prefills) {
                    if (!picked_prefill[seq->seq_id]) {
                        ++seq->srpf_deferrals;
                    }
                }
            }
        }

        // Dispatch any admission/cancellation callbacks completely unlocked
        (void)dispatch_callbacks_unlocked(pre_callbacks);

        if (wait_vision_future.valid()) {
            // Wait for ANE ViT COMPLETELY UNLOCKED (zero mutex stall!)
            auto vres = wait_vision_future.get();
            std::vector<PendingCallback> v_err_cbs;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto it = active_seqs_.begin(); it != active_seqs_.end(); ++it) {
                    if ((*it)->seq_id == wait_vision_seq_id) {
                        if (vres.has_value()) {
                            (*it)->vision_result =
                                std::make_shared<VisionEncodeResult>(std::move(*vres));
                            (*it)->vision_ready = true;
                        } else {
                            finalize_sequence_locked(
                                **it, "error", vres.error().message, false, v_err_cbs);
                            active_seqs_.erase(it);
                        }
                        break;
                    }
                }
            }
            (void)dispatch_callbacks_unlocked(v_err_cbs);
            continue; // Re-run batch preparation now that ANE embeddings are ready
        }

        break;

    flush_pre_and_return_false:
        (void)dispatch_callbacks_unlocked(pre_callbacks);
        return false;
    }

    if (batch.prefills.empty() && batch.decodes.empty()) {
        return false;
    }

    // 7. Super Core #1 Grammar FSM Mask Computation (for BOTH final prefill chunks & decode items!)
    if (!grammar_prep_items.empty()) {
        if (!grammar_worker_.is_running()) {
            grammar_worker_.start();
        }
        std::vector<std::future<GrammarMaskResult>> mask_futs;
        mask_futs.reserve(grammar_prep_items.size());

        for (const auto& gp : grammar_prep_items) {
            mask_futs.push_back(grammar_worker_.submit([session = gp.session, top32k = top32k_table_]() {
                return session->compute_mask(top32k);
            }));
        }

        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < grammar_prep_items.size(); ++i) {
            GrammarMaskResult mask = mask_futs[i].get();
            ++grammar_masks_computed_;

            uint64_t ev_val = 0;
            if (grammar_sync_event_) {
                ev_val = ++next_grammar_event_val_;
                grammar_sync_event_->set_signaled_value(ev_val);
            }

            if (mask.bypass_to_full_vocab) {
                ++grammar_bypass_count_;
                if (auto it = seq_by_id.find(grammar_prep_items[i].seq_id); it != seq_by_id.end()) {
                    it->second->last_grammar_bypassed = true;
                }
            }

            if (grammar_prep_items[i].is_prefill) {
                auto& pf_item = batch.prefills[grammar_prep_items[i].item_idx];
                pf_item.grammar_bypass_to_full_201k = mask.bypass_to_full_vocab;
                pf_item.grammar_ready_event_value = ev_val;
                pf_item.grammar_mask = std::make_shared<GrammarMaskResult>(std::move(mask));
            } else {
                auto& dec_item = batch.decodes[grammar_prep_items[i].item_idx];
                if (mask.bypass_to_full_vocab) {
                    dec_item.grammar_bypass_to_full_201k = true;
                }
                if (mask.allowed_count == 0 && !mask.is_terminated) {
                    dec_item.max_draft_tokens = 0;
                }
                dec_item.grammar_ready_event_value = ev_val;
                dec_item.grammar_mask = std::make_shared<GrammarMaskResult>(std::move(mask));
            }
        }

        batch.grammar_step_fn = [this, &seq_by_id](
                                    uint64_t seq_id,
                                    uint32_t draft_step_k,
                                    TokenId prev_draft_token) -> GrammarMaskResult {
            ActiveSequence* seq = nullptr;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto it = seq_by_id.find(seq_id);
                if (it != seq_by_id.end()) {
                    seq = it->second;
                }
            }
            if (!seq || !seq->grammar) {
                return {};
            }
            return grammar_worker_.run_sync([this, seq, draft_step_k, prev_draft_token]() {
                if (draft_step_k > 0 && prev_draft_token >= 0) {
                    if (seq->grammar->accept_token(prev_draft_token)) {
                        ++seq->speculative_grammar_pushed;
                    }
                }
                GrammarMaskResult mask = seq->grammar->compute_mask(top32k_table_);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    ++grammar_masks_computed_;
                    if (mask.bypass_to_full_vocab) {
                        ++grammar_bypass_count_;
                        seq->last_grammar_bypassed = true;
                    }
                    if (grammar_sync_event_) {
                        grammar_sync_event_->set_signaled_value(++next_grammar_event_val_);
                    }
                }
                return mask;
            });
        };
    }

    // 8. Zero-Spin PID Thermal Micro-Pacing before GPU submission
    (void)thermal_cruise_->pace_next_step(&stop_requested_);

    // 9. Execute Lockstep Batch on GPU/Mock ExecutionEngine (completely unlocked)
    const auto wall_t0 = std::chrono::steady_clock::now();
    auto step_res = engine_->execute_step(batch);
    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_t0).count();

    if (!step_res.has_value()) {
        std::vector<PendingCallback> err_cbs;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const std::string err_msg = step_res.error().message;
            for (uint64_t id : batch_prefill_ids) {
                if (auto it = seq_by_id.find(id); it != seq_by_id.end()) {
                    finalize_sequence_locked(*it->second, "error", err_msg, false, err_cbs);
                }
            }
            for (uint64_t id : batch_decode_ids) {
                if (auto it = seq_by_id.find(id); it != seq_by_id.end()) {
                    finalize_sequence_locked(*it->second, "error", err_msg, false, err_cbs);
                }
            }
            active_seqs_.erase(
                std::remove_if(
                    active_seqs_.begin(),
                    active_seqs_.end(),
                    [&](const auto& s) {
                        return std::find(batch_prefill_ids.begin(), batch_prefill_ids.end(), s->seq_id) !=
                                   batch_prefill_ids.end() ||
                               std::find(batch_decode_ids.begin(), batch_decode_ids.end(), s->seq_id) !=
                                   batch_decode_ids.end();
                    }),
                active_seqs_.end());
        }
        (void)dispatch_callbacks_unlocked(err_cbs);
        return true;
    }

    EngineBatchResult& result = *step_res;
    const double effective_wall_ms = (result.wall_duration_ms > 0.0) ? result.wall_duration_ms : wall_ms;
    const double effective_gpu_ms = (result.gpu_duration_ms > 0.0) ? result.gpu_duration_ms : effective_wall_ms;

    uint32_t step_prefill_tokens = result.total_prefill_tokens;
    if (step_prefill_tokens == 0) {
        for (uint32_t l : batch_prefill_chunk_lens) step_prefill_tokens += l;
    }
    uint32_t step_decode_tokens = result.total_decode_tokens;
    if (step_decode_tokens == 0) {
        for (const auto& out : result.decode_outputs) {
            step_decode_tokens += static_cast<uint32_t>(out.emitted_tokens.size());
        }
    }

    // 10. Feed encoder-boundary GPU timing into Zero-Spin PID Thermal Cruise
    const bool is_prefill_only = batch.decodes.empty() && !batch.prefills.empty();
    StepTimingSample timing;
    timing.gpu_duration_ms = effective_gpu_ms;
    timing.wall_duration_ms = effective_wall_ms;
    timing.tokens_processed = std::max<uint32_t>(
        1u, is_prefill_only ? step_prefill_tokens : std::max(1u, step_decode_tokens));
    timing.is_prefill = is_prefill_only;
    (void)thermal_cruise_->record_step(timing);

    // 11. Apply outputs, grammar rollbacks, varloop rho_osc guard; collect ALL callbacks under lock
    std::vector<PendingCallback> post_callbacks;
    std::vector<uint64_t> finished_seq_ids;

    auto process_verified_tokens_locked = [&](ActiveSequence& seq,
                                              const EngineSequenceOutput& out,
                                              bool from_prefill_finish) {
        // Check varloop rho_osc < 0 oscillation guard whenever N > 5
        if (seq.effective_varloop_passes > config_.varloop.oscillation_guard_min_pass) {
            OscillationCheckResult osc;
            if (!out.pass_hiddens.empty()) {
                osc = VarloopOscillationGuard::evaluate_pass_hiddens(
                    seq.effective_varloop_passes,
                    out.pass_hiddens,
                    config_.varloop.oscillation_guard_min_pass,
                    config_.varloop.oscillation_threshold);
            } else if (!out.pass_delta_cosines.empty()) {
                osc = VarloopOscillationGuard::evaluate_pass_cosines(
                    seq.effective_varloop_passes,
                    out.pass_delta_cosines,
                    config_.varloop.oscillation_guard_min_pass,
                    config_.varloop.oscillation_threshold);
            }
            if (osc.triggered || out.oscillation_halted_in_engine) {
                seq.oscillation_triggered = true;
                seq.last_rho_osc = osc.triggered ? osc.min_rho_osc : -1.0f;
                const uint32_t clamped_n = osc.triggered
                    ? osc.safe_effective_passes
                    : std::max(config_.varloop.oscillation_guard_min_pass, out.effective_varloop_passes);
                seq.effective_varloop_passes = std::min(seq.effective_varloop_passes, clamped_n);
                ++varloop_oscillation_guards_triggered_;
            }
        }

        if (out.drafted_count > 0) {
            dspark_drafted_tokens_ += out.drafted_count;
            dspark_accepted_tokens_ += std::min(out.accepted_draft_count, out.drafted_count);
        }

        // Grammar rollback on Super Core #1 when DSpark draft tokens were rejected
        if (seq.grammar && !from_prefill_finish) {
            const uint32_t accepted_drafts = std::min(out.accepted_draft_count, out.drafted_count);
            if (seq.speculative_grammar_pushed > accepted_drafts) {
                const uint32_t rejected = seq.speculative_grammar_pushed - accepted_drafts;
                grammar_worker_.run_sync([&]() {
                    (void)seq.grammar->rollback(rejected);
                });
                ++grammar_rollbacks_;
                grammar_rolled_back_tokens_ += rejected;
                seq.speculative_grammar_pushed = accepted_drafts;
            }
        }

        const uint32_t already_in_grammar = from_prefill_finish ? 0u : seq.speculative_grammar_pushed;
        const auto now = std::chrono::steady_clock::now();

        for (size_t i = 0; i < out.emitted_tokens.size(); ++i) {
            const TokenId tok = out.emitted_tokens[i];
            if (tok < 0 || static_cast<uint32_t>(tok) >= ModelConfig::real_vocab_end) {
                continue;
            }

            if (seq.grammar && i >= already_in_grammar) {
                grammar_worker_.run_sync([&]() { (void)seq.grammar->accept_token(tok); });
            }

            seq.last_emitted_token = tok;
            seq.generated_tokens.push_back(tok);
            ++seq.completion_tokens;
            ++seq.kv_pos;
            ++total_completion_tokens_;

            if (!seq.first_token_recorded) {
                seq.first_token_recorded = true;
                seq.first_token_at = now;
                seq.ttft_ms = std::chrono::duration<double, std::milli>(now - seq.submitted_at).count();
                record_ttft_locked(seq.ttft_ms);
            }

            const bool is_stop_token =
                std::find(seq.req.stop_token_ids.begin(), seq.req.stop_token_ids.end(), tok) !=
                seq.req.stop_token_ids.end();
            const bool grammar_done = seq.grammar && seq.grammar->is_terminated();

            if (is_stop_token) {
                finalize_sequence_locked(seq, "stop", "", true, post_callbacks);
                finished_seq_ids.push_back(seq.seq_id);
                return;
            }

            if (seq.req.on_token) {
                ScheduledTokenEvent ev;
                ev.token_id = tok;
                ev.is_final = false;
                ev.prompt_tokens = static_cast<uint32_t>(seq.req.prompt_tokens.size());
                ev.completion_tokens = seq.completion_tokens;
                ev.radix_hit_tokens = seq.radix_hit_tokens;
                ev.effective_varloop_passes = seq.effective_varloop_passes;
                ev.ttft_ms = seq.ttft_ms;
                post_callbacks.push_back({seq.seq_id, seq.req.on_token, std::move(ev)});
            }

            if (seq.req.cancel_flag && seq.req.cancel_flag->load(std::memory_order_relaxed)) {
                finalize_sequence_locked(seq, "cancelled", "", false, post_callbacks);
                finished_seq_ids.push_back(seq.seq_id);
                return;
            }

            if (grammar_done) {
                finalize_sequence_locked(seq, "stop", "", true, post_callbacks);
                finished_seq_ids.push_back(seq.seq_id);
                return;
            }

            if (seq.completion_tokens >= seq.req.max_tokens) {
                finalize_sequence_locked(seq, "length", "", true, post_callbacks);
                finished_seq_ids.push_back(seq.seq_id);
                return;
            }
        }
    };

    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++total_steps_executed_;

        if (effective_wall_ms > 0.0) {
            if (step_decode_tokens > 0) {
                const double inst = (static_cast<double>(step_decode_tokens) * 1000.0) / effective_wall_ms;
                ema_decode_tok_s_ = (ema_decode_tok_s_ <= 0.0) ? inst : (0.15 * inst + 0.85 * ema_decode_tok_s_);
            }
            if (step_prefill_tokens > 0) {
                const double inst = (static_cast<double>(step_prefill_tokens) * 1000.0) / effective_wall_ms;
                ema_prefill_tok_s_ = (ema_prefill_tok_s_ <= 0.0) ? inst : (0.15 * inst + 0.85 * ema_prefill_tok_s_);
            }
        }

        std::unordered_map<uint64_t, const EngineSequenceOutput*> prefill_out_map;
        for (const auto& o : result.prefill_outputs) {
            prefill_out_map[o.sequence_id] = &o;
        }
        std::unordered_map<uint64_t, const EngineSequenceOutput*> decode_out_map;
        for (const auto& o : result.decode_outputs) {
            decode_out_map[o.sequence_id] = &o;
        }

        for (size_t i = 0; i < batch_prefill_ids.size(); ++i) {
            const uint64_t id = batch_prefill_ids[i];
            const uint32_t chunk_len = batch_prefill_chunk_lens[i];
            auto it = seq_by_id.find(id);
            if (it == seq_by_id.end()) continue;
            ActiveSequence& seq = *it->second;

            seq.prefill_cursor += chunk_len;
            seq.kv_pos = seq.prefill_cursor;

            if (seq.prefill_cursor >= seq.req.prompt_tokens.size()) {
                if (prefix_cache_) {
                    prefix_cache_->insert_and_snapshot(
                        seq.seq_id, seq.slot_id, seq.req.prompt_tokens, engine_->precision_profile());
                }
                seq.phase = SeqPhase::Decoding;

                auto oit = prefill_out_map.find(id);
                if (oit != prefill_out_map.end() && !oit->second->emitted_tokens.empty()) {
                    process_verified_tokens_locked(seq, *oit->second, /*from_prefill_finish=*/true);
                } else {
                    seq.last_emitted_token = seq.req.prompt_tokens.back();
                }
            }
        }

        for (uint64_t id : batch_decode_ids) {
            auto it = seq_by_id.find(id);
            if (it == seq_by_id.end()) continue;
            auto oit = decode_out_map.find(id);
            if (oit == decode_out_map.end()) continue;
            process_verified_tokens_locked(*it->second, *oit->second, /*from_prefill_finish=*/false);
        }

        if (!finished_seq_ids.empty()) {
            active_seqs_.erase(
                std::remove_if(
                    active_seqs_.begin(),
                    active_seqs_.end(),
                    [&](const std::unique_ptr<ActiveSequence>& s) {
                        return std::find(finished_seq_ids.begin(), finished_seq_ids.end(), s->seq_id) !=
                               finished_seq_ids.end();
                    }),
                active_seqs_.end());
        }
    }

    // 12. Invoke ALL token & completion callbacks COMPLETELY UNLOCKED (zero deadlock risk!)
    const auto cancelled_by_cb = dispatch_callbacks_unlocked(post_callbacks);
    if (!cancelled_by_cb.empty()) {
        std::vector<PendingCallback> cancel_final_cbs;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = active_seqs_.begin(); it != active_seqs_.end();) {
                if (std::find(cancelled_by_cb.begin(), cancelled_by_cb.end(), (*it)->seq_id) !=
                    cancelled_by_cb.end()) {
                    finalize_sequence_locked(**it, "cancelled", "", false, cancel_final_cbs);
                    it = active_seqs_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        (void)dispatch_callbacks_unlocked(cancel_final_cbs);
    }

    return true;
}

SchedulerStats Scheduler::stats() const {
    SchedulerStats out;
    out.thermal = thermal_cruise_ ? thermal_cruise_->stats() : ThermalCruiseStats{};
    if (prefix_cache_) {
        out.radix = prefix_cache_->stats();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    out.max_batch_size = config_.max_batch_size;
    out.active_streams = static_cast<uint32_t>(active_seqs_.size());
    out.queued_requests = static_cast<uint32_t>(waiting_queue_.size());

    for (const auto& s : active_seqs_) {
        if (s->phase == SeqPhase::Decoding) {
            ++out.active_decoding_streams;
        } else {
            ++out.active_prefilling_streams;
        }
    }
    for (bool used : slot_in_use_) {
        if (used) ++out.pinned_slots_in_use;
    }

    out.total_requests_submitted = total_requests_submitted_;
    out.total_requests_completed = total_requests_completed_;
    out.total_requests_cancelled = total_requests_cancelled_;
    out.total_steps_executed = total_steps_executed_;
    out.total_prompt_tokens = total_prompt_tokens_;
    out.total_completion_tokens = total_completion_tokens_;
    out.swa_eviction_count = 0;

    out.decode_tok_per_sec = ema_decode_tok_s_;
    out.prefill_tok_per_sec = ema_prefill_tok_s_;

    if (!recent_ttft_ms_.empty()) {
        std::vector<double> sorted(recent_ttft_ms_.begin(), recent_ttft_ms_.end());
        out.avg_ttft_ms =
            std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(sorted.size());
        std::sort(sorted.begin(), sorted.end());
        const size_t p99_idx = std::min(
            sorted.size() - 1,
            static_cast<size_t>(std::ceil(0.99 * static_cast<double>(sorted.size()))) - 1);
        out.p99_ttft_ms = sorted[p99_idx];
    }

    out.radix_hit_tokens = std::max(radix_hit_tokens_, out.radix.hit_tokens);
    out.radix_miss_tokens = std::max(radix_miss_tokens_, out.radix.miss_tokens);
    out.radix_anchor_restores = std::max(radix_anchor_restores_, out.radix.anchor_snapshot_hits);
    out.vision_dispatches = vision_dispatches_;
    out.vision_overlapped_text_tokens = vision_overlapped_text_tokens_;

    out.dspark_drafted_tokens = dspark_drafted_tokens_;
    out.dspark_accepted_tokens = dspark_accepted_tokens_;
    out.dspark_acceptance_rate = (dspark_drafted_tokens_ > 0)
        ? static_cast<double>(dspark_accepted_tokens_) / static_cast<double>(dspark_drafted_tokens_)
        : 0.0;

    out.grammar_masks_computed = grammar_masks_computed_;
    out.grammar_bypass_count = grammar_bypass_count_;
    out.grammar_rollbacks = grammar_rollbacks_;
    out.grammar_rolled_back_tokens = grammar_rolled_back_tokens_;

    out.varloop_research_mode = config_.varloop.research_profile_enabled;
    out.current_turn_varloop_passes = turn_varloop_passes_.load(std::memory_order_acquire);
    out.varloop_dspark_suppressions = varloop_dspark_suppressions_;
    out.varloop_oscillation_guards_triggered = varloop_oscillation_guards_triggered_;
    return out;
}

} // namespace octoling
