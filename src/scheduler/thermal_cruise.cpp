#include "octoling/thermal_cruise.hpp"

#include <algorithm>
#include <cmath>
#include <sys/resource.h>

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace octoling {

bool set_current_thread_qos(ThreadQoS qos) noexcept {
#ifdef __APPLE__
    qos_class_t cls = QOS_CLASS_USER_INITIATED;
    switch (qos) {
        case ThreadQoS::SuperCoreInteractive:
            cls = QOS_CLASS_USER_INTERACTIVE;
            break;
        case ThreadQoS::PerfCoreInitiated:
            cls = QOS_CLASS_USER_INITIATED;
            break;
        case ThreadQoS::BackgroundUtility:
            cls = QOS_CLASS_UTILITY;
            break;
    }
    return pthread_set_qos_class_self_np(cls, 0) == 0;
#else
    (void)qos;
    return true;
#endif
}

// -----------------------------------------------------------------------------
// ThermalProfile presets
// -----------------------------------------------------------------------------
ThermalProfile ThermalProfile::for_machine(HostMachineClass cls) {
    ThermalProfile p;
    p.machine_class = cls;
    switch (cls) {
        case HostMachineClass::MacBookPro16:
            p.profile_name = "mbp16";
            p.target_retention = 0.90;
            p.chunk_by_state = {1024, 512, 256, 128};
            p.kp = 0.35;
            p.ki = 0.06;
            p.kd = 0.10;
            p.integral_clamp = 2.0;
            p.max_pacing_delay_us = 2500;
            p.step_up_cooldown_steps = 32;
            p.step_up_cooldown_ms = 5000;
            break;
        case HostMachineClass::MacStudio:
            p.profile_name = "mac_studio";
            p.target_retention = 0.98;
            p.chunk_by_state = {1024, 1024, 512, 256};
            p.kp = 0.18;
            p.ki = 0.03;
            p.kd = 0.05;
            p.integral_clamp = 1.5;
            p.max_pacing_delay_us = 1000;
            p.step_up_cooldown_steps = 16;
            p.step_up_cooldown_ms = 3000;
            break;
        case HostMachineClass::MacBookPro14:
            p.profile_name = "mbp14";
            p.target_retention = 0.88;
            p.chunk_by_state = {512, 256, 256, 128};
            p.kp = 0.40;
            p.ki = 0.07;
            p.kd = 0.12;
            p.integral_clamp = 2.0;
            p.max_pacing_delay_us = 3500;
            p.step_up_cooldown_steps = 48;
            p.step_up_cooldown_ms = 6000;
            break;
        case HostMachineClass::Unknown:
        default:
            p.profile_name = "generic";
            p.target_retention = 0.90;
            p.chunk_by_state = {1024, 512, 256, 128};
            p.kp = 0.30;
            p.ki = 0.05;
            p.kd = 0.08;
            p.integral_clamp = 2.0;
            p.max_pacing_delay_us = 2500;
            p.step_up_cooldown_steps = 32;
            p.step_up_cooldown_ms = 5000;
            break;
    }
    return p;
}

ThermalProfile ThermalProfile::for_hw_model(std::string_view hw_model) {
    return for_machine(classify_machine_model(hw_model));
}

// -----------------------------------------------------------------------------
// Static helpers
// -----------------------------------------------------------------------------
uint32_t ThermalCruise::clamp_to_valid_chunk(uint32_t raw_c) noexcept {
    if (raw_c <= 128) return 128;
    if (raw_c <= 256) return 256;
    if (raw_c <= 512) return 512;
    if (raw_c <= 1024) return 1024;
    return 2048;
}

uint32_t ThermalCruise::step_down_chunk(uint32_t c, uint32_t min_c) noexcept {
    const uint32_t floor_c = clamp_to_valid_chunk(min_c);
    uint32_t next = 128;
    if (c > 1024) {
        next = 1024;
    } else if (c > 512) {
        next = 512;
    } else if (c > 256) {
        next = 256;
    } else {
        next = 128;
    }
    return std::max(next, floor_c);
}

uint32_t ThermalCruise::step_up_chunk(uint32_t c, uint32_t max_c) noexcept {
    const uint32_t ceil_c = clamp_to_valid_chunk(max_c);
    uint32_t next = 2048;
    if (c < 256) {
        next = 256;
    } else if (c < 512) {
        next = 512;
    } else if (c < 1024) {
        next = 1024;
    } else {
        next = 2048;
    }
    return std::min(next, ceil_c);
}

uint64_t ThermalCruise::now_steady_ms() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

double ThermalCruise::read_process_cpu_seconds() noexcept {
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0.0;
    }
    const double user_s = static_cast<double>(ru.ru_utime.tv_sec) +
                          static_cast<double>(ru.ru_utime.tv_usec) * 1e-6;
    const double sys_s = static_cast<double>(ru.ru_stime.tv_sec) +
                         static_cast<double>(ru.ru_stime.tv_usec) * 1e-6;
    return user_s + sys_s;
}

// -----------------------------------------------------------------------------
// ThermalCruise implementation
// -----------------------------------------------------------------------------
ThermalCruise::ThermalCruise(
    ThermalCruiseConfig config,
    std::function<ThermalState()> thermal_poller)
    : config_(std::move(config)),
      host_info_(query_host_hardware_info()),
      thermal_poller_(std::move(thermal_poller))
{
    if (config_.hw_model_override.has_value()) {
        host_info_.hw_model = *config_.hw_model_override;
        host_info_.machine_class = classify_machine_model(host_info_.hw_model);
    }
    if (config_.machine_override.has_value()) {
        host_info_.machine_class = *config_.machine_override;
    }
    if (host_info_.cpu_total_cores == 0) {
        host_info_.cpu_total_cores = 18;
    }

    profile_ = ThermalProfile::for_machine(host_info_.machine_class);
    if (config_.retention_target_override.has_value()) {
        profile_.target_retention = std::clamp(*config_.retention_target_override, 0.50, 1.00);
    }
    if (config_.step_up_cooldown_steps_override.has_value()) {
        profile_.step_up_cooldown_steps = *config_.step_up_cooldown_steps_override;
    }
    if (config_.step_up_cooldown_ms_override.has_value()) {
        profile_.step_up_cooldown_ms = *config_.step_up_cooldown_ms_override;
    }
    if (config_.max_pacing_delay_us_override.has_value()) {
        profile_.max_pacing_delay_us = *config_.max_pacing_delay_us_override;
    }

    config_.min_chunk_size = clamp_to_valid_chunk(config_.min_chunk_size);
    config_.max_chunk_size = clamp_to_valid_chunk(config_.max_chunk_size);
    if (config_.min_chunk_size > config_.max_chunk_size) {
        config_.min_chunk_size = config_.max_chunk_size;
    }
    config_.locked_chunk_size = clamp_to_valid_chunk(config_.locked_chunk_size);

    if (!thermal_poller_) {
        thermal_poller_ = []() { return query_system_thermal_state(); };
    }

    reset();
}

ThermalCruise::~ThermalCruise() {
    wake_pacer();
}

void ThermalCruise::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    current_state_ = ThermalState::Nominal;
    current_chunk_size_ = config_.lock_chunk_size
        ? config_.locked_chunk_size
        : std::clamp(profile_.chunk_by_state[0], config_.min_chunk_size, config_.max_chunk_size);
    current_pacing_us_ = 0;
    last_thermal_poll_ms_ = 0;

    cool_since_ms_ = 0;
    cool_steps_ = 0;

    pid_integral_ = 0.0;
    pid_prev_error_ = 0.0;
    last_step_ms_ = 0;
    last_pid_output_ = 0.0;

    total_steps_ = 0;
    decode_steps_ = 0;
    prefill_steps_ = 0;

    baseline_decode_gpu_ms_ = 0.0;
    baseline_accum_ms_ = 0.0;
    baseline_samples_ = 0;

    ema_decode_gpu_ms_ = 0.0;
    peak_decode_tok_s_ = 0.0;
    current_decode_tok_s_ = 0.0;
    current_retention_ = 1.0;
    min_retention_ = 1.0;
    retention_sum_ = 0.0;
    retention_samples_ = 0;

    steps_per_state_ = {0, 0, 0, 0};
    chunk_step_downs_ = 0;
    chunk_step_ups_ = 0;
    total_pacing_sleep_us_ = 0;
    pacing_sleep_calls_ = 0;

    cpu_start_wall_ = std::chrono::steady_clock::now();
    cpu_start_proc_sec_ = read_process_cpu_seconds();
}

ThermalState ThermalCruise::poll_thermal_state_locked(uint64_t now_ms) {
    if (last_thermal_poll_ms_ == 0 ||
        now_ms < last_thermal_poll_ms_ ||
        (now_ms - last_thermal_poll_ms_) >= config_.thermal_poll_interval_ms) {
        current_state_ = thermal_poller_();
        last_thermal_poll_ms_ = now_ms;
    }
    return current_state_;
}

double ThermalCruise::thermal_state_pressure(ThermalState state) const noexcept {
    // Mac Studio has significantly more heatsink headroom under Fair thermal state.
    const bool is_studio = (profile_.machine_class == HostMachineClass::MacStudio);
    switch (state) {
        case ThermalState::Nominal:  return 0.0;
        case ThermalState::Fair:     return is_studio ? 0.05 : 0.22;
        case ThermalState::Serious:  return is_studio ? 0.35 : 0.55;
        case ThermalState::Critical: return 0.90;
    }
    return 0.0;
}

ThermalDecision ThermalCruise::record_step(const StepTimingSample& sample) {
    std::lock_guard<std::mutex> lock(mutex_);

    const uint64_t now_ms = (sample.timestamp_ms > 0) ? sample.timestamp_ms : now_steady_ms();
    const ThermalState state = sample.thermal_state.has_value()
        ? *sample.thermal_state
        : poll_thermal_state_locked(now_ms);
    current_state_ = state;

    const size_t state_idx = std::min<size_t>(static_cast<size_t>(state), 3u);
    ++total_steps_;
    ++steps_per_state_[state_idx];

    const double gpu_ms = std::max(0.0, sample.gpu_duration_ms);
    const double wall_ms = (sample.wall_duration_ms > 0.0) ? sample.wall_duration_ms : gpu_ms;
    const uint32_t tokens = std::max<uint32_t>(1u, sample.tokens_processed);

    double latency_drift_ratio = 1.0;

    if (sample.is_prefill) {
        ++prefill_steps_;
    } else {
        ++decode_steps_;
        if (gpu_ms > 0.0) {
            const double per_tok_gpu_ms = gpu_ms / static_cast<double>(tokens);
            if (ema_decode_gpu_ms_ <= 0.0) {
                ema_decode_gpu_ms_ = per_tok_gpu_ms;
            } else {
                ema_decode_gpu_ms_ =
                    config_.ema_alpha * per_tok_gpu_ms + (1.0 - config_.ema_alpha) * ema_decode_gpu_ms_;
            }

            // Calibrate nominal baseline over warmup window (or first Nominal steps)
            if (baseline_samples_ < config_.warmup_steps && state == ThermalState::Nominal) {
                baseline_accum_ms_ += per_tok_gpu_ms;
                ++baseline_samples_;
                baseline_decode_gpu_ms_ = baseline_accum_ms_ / static_cast<double>(baseline_samples_);
            } else if (baseline_decode_gpu_ms_ <= 0.0) {
                baseline_decode_gpu_ms_ = per_tok_gpu_ms;
            } else if (state == ThermalState::Nominal && per_tok_gpu_ms < baseline_decode_gpu_ms_) {
                // Gently track faster nominal floor without letting noise dominate
                baseline_decode_gpu_ms_ = 0.05 * per_tok_gpu_ms + 0.95 * baseline_decode_gpu_ms_;
            }

            if (baseline_decode_gpu_ms_ > 0.0) {
                latency_drift_ratio = ema_decode_gpu_ms_ / baseline_decode_gpu_ms_;
            }
        }

        if (wall_ms > 0.0) {
            const double inst_tok_s = (static_cast<double>(tokens) * 1000.0) / wall_ms;
            if (current_decode_tok_s_ <= 0.0) {
                current_decode_tok_s_ = inst_tok_s;
            } else {
                current_decode_tok_s_ =
                    config_.ema_alpha * inst_tok_s + (1.0 - config_.ema_alpha) * current_decode_tok_s_;
            }

            // Record peak throughput after warmup so single-step jitter does not bias retention
            if (decode_steps_ >= std::max<uint32_t>(1u, config_.warmup_steps / 2u)) {
                if (current_decode_tok_s_ > peak_decode_tok_s_) {
                    peak_decode_tok_s_ = current_decode_tok_s_;
                }
            } else if (peak_decode_tok_s_ <= 0.0) {
                peak_decode_tok_s_ = current_decode_tok_s_;
            }

            if (peak_decode_tok_s_ > 1e-9) {
                current_retention_ = std::clamp(current_decode_tok_s_ / peak_decode_tok_s_, 0.0, 1.0);
                if (decode_steps_ >= config_.warmup_steps) {
                    min_retention_ = std::min(min_retention_, current_retention_);
                    retention_sum_ += current_retention_;
                    ++retention_samples_;
                }
            }
        }
    }

    // --- 1. PID Inter-Step Micro-Pacing Computation ---
    const double state_pressure = thermal_state_pressure(state);
    // Allowed latency expansion before approaching retention floor (e.g. 1/0.90 = 1.111x)
    const double drift_ceiling = 1.0 / std::max(0.50, profile_.target_retention);
    // Start applying gentle PID pressure once GPU latency drifts halfway toward ceiling
    const double drift_onset = 1.0 + 0.5 * (drift_ceiling - 1.0);
    const double drift_error = std::max(0.0, latency_drift_ratio - drift_onset);
    const double error = state_pressure + drift_error;

    const double dt_s = (last_step_ms_ > 0 && now_ms > last_step_ms_)
        ? std::clamp(static_cast<double>(now_ms - last_step_ms_) * 1e-3, 1e-3, 1.0)
        : 0.015; // ~15 ms nominal decode step
    last_step_ms_ = now_ms;

    if (error <= 1e-6) {
        // Decay integrator smoothly back to 0 when Nominal & drift-free
        pid_integral_ *= 0.85;
        if (pid_integral_ < 1e-4) pid_integral_ = 0.0;
    } else {
        pid_integral_ = std::clamp(
            pid_integral_ + error * dt_s, 0.0, profile_.integral_clamp);
    }

    const double derivative = (error - pid_prev_error_) / dt_s;
    pid_prev_error_ = error;

    const double raw_u =
        profile_.kp * error + profile_.ki * pid_integral_ + profile_.kd * std::max(0.0, derivative);
    last_pid_output_ = std::clamp(raw_u, 0.0, 1.0);

    if (!config_.enable_micro_pacing || (state == ThermalState::Nominal && drift_error <= 0.0)) {
        current_pacing_us_ = 0;
    } else {
        current_pacing_us_ = static_cast<uint32_t>(
            std::llround(last_pid_output_ * static_cast<double>(profile_.max_pacing_delay_us)));
    }

    // --- 2. Dynamic Prefill Chunk Size C in {1024, 512, 256, 128} ---
    if (config_.lock_chunk_size) {
        current_chunk_size_ = config_.locked_chunk_size;
    } else {
        uint32_t target_c = std::clamp(
            profile_.chunk_by_state[state_idx], config_.min_chunk_size, config_.max_chunk_size);

        // If GPU frequency downclocking is detected early via CounterHeap timestamps,
        // proactively step down one notch even before OS thermalState updates.
        if (latency_drift_ratio > drift_ceiling) {
            target_c = std::min(target_c, step_down_chunk(current_chunk_size_, config_.min_chunk_size));
        }

        if (target_c < current_chunk_size_) {
            // Immediate step-down on thermal pressure
            current_chunk_size_ = clamp_to_valid_chunk(target_c);
            ++chunk_step_downs_;
            cool_steps_ = 0;
            cool_since_ms_ = 0;
        } else if (target_c > current_chunk_size_) {
            // Hysteresis: require sustained cool steps AND cooldown time before stepping back up
            if (cool_since_ms_ == 0) {
                cool_since_ms_ = now_ms;
            }
            ++cool_steps_;
            const uint64_t cool_elapsed_ms = (now_ms >= cool_since_ms_) ? (now_ms - cool_since_ms_) : 0;
            if (cool_steps_ >= profile_.step_up_cooldown_steps &&
                cool_elapsed_ms >= profile_.step_up_cooldown_ms) {
                current_chunk_size_ = step_up_chunk(current_chunk_size_, target_c);
                ++chunk_step_ups_;
                cool_steps_ = 0;
                cool_since_ms_ = now_ms;
            }
        } else {
            cool_steps_ = 0;
            cool_since_ms_ = 0;
        }
    }

    ThermalDecision decision;
    decision.thermal_state = current_state_;
    decision.prefill_chunk_size = current_chunk_size_;
    decision.inter_step_pacing_us = current_pacing_us_;
    decision.pid_output = last_pid_output_;
    decision.retention_ratio = current_retention_;
    decision.latency_drift_ratio = latency_drift_ratio;
    return decision;
}

ThermalDecision ThermalCruise::record_commit_feedback(
    const CommitFeedback& feedback,
    uint32_t tokens_processed,
    bool is_prefill)
{
    StepTimingSample sample;
    sample.gpu_duration_ms = feedback.gpu_duration_ms();
    sample.wall_duration_ms = sample.gpu_duration_ms;
    sample.tokens_processed = tokens_processed;
    sample.is_prefill = is_prefill;
    return record_step(sample);
}

ThermalDecision ThermalCruise::record_counter_heap_ms(
    double encoder_gpu_ms,
    uint32_t tokens_processed,
    bool is_prefill)
{
    StepTimingSample sample;
    sample.gpu_duration_ms = encoder_gpu_ms;
    sample.wall_duration_ms = encoder_gpu_ms;
    sample.tokens_processed = tokens_processed;
    sample.is_prefill = is_prefill;
    return record_step(sample);
}

uint32_t ThermalCruise::recommended_prefill_chunk(
    bool multi_agent_active,
    uint32_t multi_agent_cap) const noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.lock_chunk_size) {
        return config_.locked_chunk_size;
    }
    if (multi_agent_active) {
        return clamp_to_valid_chunk(std::min(current_chunk_size_, multi_agent_cap));
    }
    return current_chunk_size_;
}

uint32_t ThermalCruise::recommended_pacing_us() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_pacing_us_;
}

ThermalState ThermalCruise::current_thermal_state() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_state_;
}

void ThermalCruise::set_fixed_chunk_size(std::optional<uint32_t> fixed_c) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (fixed_c.has_value()) {
        config_.lock_chunk_size = true;
        config_.locked_chunk_size = clamp_to_valid_chunk(*fixed_c);
        current_chunk_size_ = config_.locked_chunk_size;
    } else {
        config_.lock_chunk_size = false;
    }
}

bool ThermalCruise::pace_next_step(const std::atomic<bool>* cancel_flag) {
    std::unique_lock<std::mutex> lock(mutex_);
    const uint32_t delay_us = current_pacing_us_;
    if (delay_us == 0) {
        return true;
    }
    if (wake_requested_) {
        wake_requested_ = false;
        return false;
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    // Strictly kernel-backed sleep via condition_variable (ZERO busy-wait spin loops!)
    const bool interrupted = pace_cv_.wait_for(
        lock,
        std::chrono::microseconds(delay_us),
        [this, cancel_flag]() {
            return wake_requested_ ||
                   (cancel_flag && cancel_flag->load(std::memory_order_relaxed));
        });
    if (wake_requested_) {
        wake_requested_ = false;
    }
    const auto elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());
    total_pacing_sleep_us_ += elapsed_us;
    ++pacing_sleep_calls_;
    return !interrupted;
}

void ThermalCruise::wake_pacer() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        wake_requested_ = true;
    }
    pace_cv_.notify_all();
}

CpuResidencyTelemetry ThermalCruise::sample_cpu_telemetry() const {
    std::lock_guard<std::mutex> lock(mutex_);
    CpuResidencyTelemetry out;
    out.total_cpu_cores = std::max<uint32_t>(1u, host_info_.cpu_total_cores);

    const double wall_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - cpu_start_wall_).count();
    const double proc_s = std::max(0.0, read_process_cpu_seconds() - cpu_start_proc_sec_);

    if (wall_s > 1e-4) {
        out.active_core_equivalents = proc_s / wall_s;
        out.host_cpu_percent =
            100.0 * out.active_core_equivalents / static_cast<double>(out.total_cpu_cores);
    } else {
        out.active_core_equivalents = 0.0;
        out.host_cpu_percent = 0.0;
    }

    const uint32_t busy_cores = static_cast<uint32_t>(
        std::min<double>(out.total_cpu_cores, std::ceil(out.active_core_equivalents)));
    out.estimated_parked_cores =
        (out.total_cpu_cores > busy_cores) ? (out.total_cpu_cores - busy_cores) : 0;

    const uint32_t required_parked = (out.total_cpu_cores >= 18) ? 12u : (out.total_cpu_cores / 2u);
    out.meets_low_cpu_target =
        (out.host_cpu_percent < 2.0) && (out.estimated_parked_cores >= required_parked);
    return out;
}

ThermalCruiseStats ThermalCruise::stats() const {
    CpuResidencyTelemetry cpu_tel = sample_cpu_telemetry();
    std::lock_guard<std::mutex> lock(mutex_);
    ThermalCruiseStats s;
    s.machine_class = host_info_.machine_class;
    s.hw_model = host_info_.hw_model;
    s.profile_name = profile_.profile_name;
    s.target_retention = profile_.target_retention;

    s.current_state = current_state_;
    s.current_chunk_size = current_chunk_size_;
    s.current_pacing_us = current_pacing_us_;

    s.total_steps = total_steps_;
    s.decode_steps = decode_steps_;
    s.prefill_steps = prefill_steps_;

    s.baseline_decode_gpu_ms = baseline_decode_gpu_ms_;
    s.ema_decode_gpu_ms = ema_decode_gpu_ms_;
    s.peak_decode_tok_per_sec = peak_decode_tok_s_;
    s.current_decode_tok_per_sec = current_decode_tok_s_;
    s.current_retention_ratio = current_retention_;
    s.min_retention_ratio = min_retention_;
    s.mean_retention_ratio = (retention_samples_ > 0)
        ? (retention_sum_ / static_cast<double>(retention_samples_))
        : current_retention_;

    s.steps_per_state = steps_per_state_;
    s.chunk_step_downs = chunk_step_downs_;
    s.chunk_step_ups = chunk_step_ups_;
    s.total_pacing_sleep_us = total_pacing_sleep_us_;
    s.pacing_sleep_calls = pacing_sleep_calls_;
    s.cpu = cpu_tel;
    return s;
}

} // namespace octoling
