#pragma once

#include "octoling/metal4_hal.hpp"
#include "octoling/types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace octoling {

// -----------------------------------------------------------------------------
// Zero-Spin Thread QoS Helpers (Apple M5 Max: 6 Super + 12 Perf, >=12 Parked)
// -----------------------------------------------------------------------------
enum class ThreadQoS : uint8_t {
    SuperCoreInteractive = 0, // QOS_CLASS_USER_INTERACTIVE (Super Core #0 encoder, #1 grammar FSM)
    PerfCoreInitiated = 1,    // QOS_CLASS_USER_INITIATED (Radix lookup / request dispatch)
    BackgroundUtility = 2,    // QOS_CLASS_UTILITY (Async NVMe reboot snapshot persistence)
};

// Sets Darwin pthread QoS class on the calling thread. Returns true on success.
bool set_current_thread_qos(ThreadQoS qos) noexcept;

// -----------------------------------------------------------------------------
// Machine-Class Thermal Profiles (MBP 16" Mac17,7 >=90% vs Mac Studio >=98%)
// -----------------------------------------------------------------------------
inline constexpr std::array<uint32_t, 5> kValidPrefillChunkLadder = {128, 256, 512, 1024, 2048};

struct ThermalProfile {
    HostMachineClass machine_class = HostMachineClass::Unknown;
    std::string profile_name = "unknown";

    // Sustained/peak 10-minute throughput retention target (0.90 MBP 16", 0.98 Mac Studio)
    double target_retention = 0.90;

    // Prefill chunk size C in {1024, 512, 256, 128} indexed by ThermalState [0..3]
    std::array<uint32_t, 4> chunk_by_state = {1024, 512, 256, 128};

    // PID gains mapping thermal pressure + latency drift into inter-step micro-pacing
    double kp = 0.30;
    double ki = 0.05;
    double kd = 0.08;
    double integral_clamp = 2.0;

    // Upper bound on kernel-sleep micro-pacing delay between steps (microseconds)
    uint32_t max_pacing_delay_us = 2500;

    // Hysteresis before stepping prefill chunk C back up after cooling down
    uint32_t step_up_cooldown_steps = 32;
    uint64_t step_up_cooldown_ms = 5000;

    [[nodiscard]] static ThermalProfile for_machine(HostMachineClass cls);
    [[nodiscard]] static ThermalProfile for_hw_model(std::string_view hw_model);
};

// -----------------------------------------------------------------------------
// Thermal Cruise Configuration & Input Telemetry Samples
// -----------------------------------------------------------------------------
struct ThermalCruiseConfig {
    std::optional<HostMachineClass> machine_override;
    std::optional<std::string> hw_model_override;
    std::optional<double> retention_target_override;

    // Fixed-C lock for Tier 4 0-ULP deterministic replay (disables dynamic chunk stepping)
    bool lock_chunk_size = false;
    uint32_t locked_chunk_size = 1024;

    uint32_t min_chunk_size = 128;
    uint32_t max_chunk_size = 1024;

    // Baseline calibration & EWMA smoothing
    uint32_t warmup_steps = 8;
    double ema_alpha = 0.15;
    uint64_t thermal_poll_interval_ms = 250;

    // Optional PID / cooldown overrides (0 or negative keeps profile default)
    std::optional<uint32_t> step_up_cooldown_steps_override;
    std::optional<uint64_t> step_up_cooldown_ms_override;
    std::optional<uint32_t> max_pacing_delay_us_override;
    bool enable_micro_pacing = true;
};

struct StepTimingSample {
    // Encoder-boundary GPU time from MTL4CounterHeap or MTL4CommitFeedback
    double gpu_duration_ms = 0.0;
    // Optional wall-clock step time (falls back to gpu_duration_ms if <= 0)
    double wall_duration_ms = 0.0;
    // Number of tokens processed in this step (decode tokens or prefill chunk tokens)
    uint32_t tokens_processed = 1;
    bool is_prefill = false;
    // Monotonic timestamp in milliseconds (0 = sample steady_clock automatically)
    uint64_t timestamp_ms = 0;
    // Optional injected thermal state (for deterministic tests; unset polls OS)
    std::optional<ThermalState> thermal_state;
};

struct CpuResidencyTelemetry {
    double host_cpu_percent = 0.0;        // % of total host CPU capacity consumed by process
    double active_core_equivalents = 0.0; // Effective number of busy CPU cores
    uint32_t total_cpu_cores = 18;
    uint32_t estimated_parked_cores = 18;
    bool meets_low_cpu_target = true;     // host_cpu_percent < 2.0 && parked >= 12 (on 18-core)
};

struct ThermalDecision {
    ThermalState thermal_state = ThermalState::Nominal;
    uint32_t prefill_chunk_size = 1024; // Always in {128, 256, 512, 1024}
    uint32_t inter_step_pacing_us = 0;  // Zero-spin kernel sleep duration before next step
    double pid_output = 0.0;            // Normalized PID throttle output in [0.0, 1.0]
    double retention_ratio = 1.0;       // current_tok_per_sec / peak_tok_per_sec
    double latency_drift_ratio = 1.0;   // ema_gpu_ms / baseline_gpu_ms
};

struct ThermalCruiseStats {
    HostMachineClass machine_class = HostMachineClass::Unknown;
    std::string hw_model;
    std::string profile_name;
    double target_retention = 0.90;

    ThermalState current_state = ThermalState::Nominal;
    uint32_t current_chunk_size = 1024;
    uint32_t current_pacing_us = 0;

    uint64_t total_steps = 0;
    uint64_t decode_steps = 0;
    uint64_t prefill_steps = 0;

    double baseline_decode_gpu_ms = 0.0;
    double ema_decode_gpu_ms = 0.0;
    double peak_decode_tok_per_sec = 0.0;
    double current_decode_tok_per_sec = 0.0;
    double current_retention_ratio = 1.0;
    double min_retention_ratio = 1.0;
    double mean_retention_ratio = 1.0;

    std::array<uint64_t, 4> steps_per_state = {0, 0, 0, 0};
    uint64_t chunk_step_downs = 0;
    uint64_t chunk_step_ups = 0;
    uint64_t total_pacing_sleep_us = 0;
    uint64_t pacing_sleep_calls = 0;

    CpuResidencyTelemetry cpu;

    [[nodiscard]] bool meets_retention_target() const noexcept {
        return current_retention_ratio >= target_retention;
    }
};

// -----------------------------------------------------------------------------
// Zero-Spin PID Thermal Cruise Controller
// -----------------------------------------------------------------------------
class ThermalCruise {
public:
    explicit ThermalCruise(
        ThermalCruiseConfig config = {},
        std::function<ThermalState()> thermal_poller = {});
    ~ThermalCruise();

    ThermalCruise(const ThermalCruise&) = delete;
    ThermalCruise& operator=(const ThermalCruise&) = delete;

    // Ingest encoder-boundary GPU timing + thermal state and update chunk C & PID pacing.
    [[nodiscard]] ThermalDecision record_step(const StepTimingSample& sample);

    // Convenience adapters for Metal 4 HAL telemetry primitives.
    [[nodiscard]] ThermalDecision record_commit_feedback(
        const CommitFeedback& feedback,
        uint32_t tokens_processed,
        bool is_prefill = false);

    [[nodiscard]] ThermalDecision record_counter_heap_ms(
        double encoder_gpu_ms,
        uint32_t tokens_processed,
        bool is_prefill = false);

    // Returns current recommended prefill chunk C in {128, 256, 512, 1024}.
    // When multi_agent_active == true, caps at multi_agent_cap (default 256 for piggybacking).
    [[nodiscard]] uint32_t recommended_prefill_chunk(
        bool multi_agent_active = false,
        uint32_t multi_agent_cap = 256) const noexcept;

    [[nodiscard]] uint32_t recommended_pacing_us() const noexcept;
    [[nodiscard]] ThermalState current_thermal_state() const noexcept;
    [[nodiscard]] const ThermalProfile& profile() const noexcept { return profile_; }

    // Lock or unlock fixed prefill chunk size C (for Tier 4 0-ULP replay determinism).
    void set_fixed_chunk_size(std::optional<uint32_t> fixed_c);

    // Zero-spin kernel sleep (std::condition_variable::wait_for) for the current PID
    // inter-step micro-pacing delay. Never busy-waits or spins CPU cores!
    // Returns true if the full pacing interval elapsed, false if woken early or cancelled.
    bool pace_next_step(const std::atomic<bool>* cancel_flag = nullptr);

    // Interrupt any thread currently sleeping inside pace_next_step().
    void wake_pacer();

    // Reset PID integrator, peak/baseline tracking, and counters (keeps profile & config).
    void reset();

    [[nodiscard]] ThermalCruiseStats stats() const;
    [[nodiscard]] CpuResidencyTelemetry sample_cpu_telemetry() const;

    // Snap arbitrary chunk size to nearest valid value in {128, 256, 512, 1024}.
    [[nodiscard]] static uint32_t clamp_to_valid_chunk(uint32_t raw_c) noexcept;
    [[nodiscard]] static uint32_t step_down_chunk(uint32_t c, uint32_t min_c = 128) noexcept;
    [[nodiscard]] static uint32_t step_up_chunk(uint32_t c, uint32_t max_c = 1024) noexcept;

private:
    static uint64_t now_steady_ms() noexcept;
    static double read_process_cpu_seconds() noexcept;

    ThermalState poll_thermal_state_locked(uint64_t now_ms);
    double thermal_state_pressure(ThermalState state) const noexcept;

    ThermalCruiseConfig config_;
    ThermalProfile profile_;
    HostHardwareInfo host_info_;
    std::function<ThermalState()> thermal_poller_;

    mutable std::mutex mutex_;
    std::condition_variable pace_cv_;
    bool wake_requested_ = false;

    // Current control state
    ThermalState current_state_ = ThermalState::Nominal;
    uint32_t current_chunk_size_ = 1024;
    uint32_t current_pacing_us_ = 0;
    uint64_t last_thermal_poll_ms_ = 0;

    // Hysteresis tracking for chunk step-up
    uint64_t cool_since_ms_ = 0;
    uint32_t cool_steps_ = 0;

    // PID state
    double pid_integral_ = 0.0;
    double pid_prev_error_ = 0.0;
    uint64_t last_step_ms_ = 0;
    double last_pid_output_ = 0.0;

    // Throughput & latency baseline tracking
    uint64_t total_steps_ = 0;
    uint64_t decode_steps_ = 0;
    uint64_t prefill_steps_ = 0;

    double baseline_decode_gpu_ms_ = 0.0;
    double baseline_accum_ms_ = 0.0;
    uint32_t baseline_samples_ = 0;

    double ema_decode_gpu_ms_ = 0.0;
    double peak_decode_tok_s_ = 0.0;
    double current_decode_tok_s_ = 0.0;
    double current_retention_ = 1.0;
    double min_retention_ = 1.0;
    double retention_sum_ = 0.0;
    uint64_t retention_samples_ = 0;

    std::array<uint64_t, 4> steps_per_state_ = {0, 0, 0, 0};
    uint64_t chunk_step_downs_ = 0;
    uint64_t chunk_step_ups_ = 0;
    uint64_t total_pacing_sleep_us_ = 0;
    uint64_t pacing_sleep_calls_ = 0;

    // Host CPU residency baseline (measured via getrusage)
    std::chrono::steady_clock::time_point cpu_start_wall_;
    double cpu_start_proc_sec_ = 0.0;
};

} // namespace octoling
