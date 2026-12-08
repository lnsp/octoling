#include "octoling/thermal_cruise.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

void test_machine_profiles() {
    using namespace octoling;

    const auto mbp16 = ThermalProfile::for_hw_model("Mac17,7");
    CHECK(mbp16.machine_class == HostMachineClass::MacBookPro16);
    CHECK(mbp16.target_retention >= 0.90);
    CHECK(mbp16.chunk_by_state[0] == 1024);
    CHECK(mbp16.chunk_by_state[1] == 512);
    CHECK(mbp16.chunk_by_state[2] == 256);
    CHECK(mbp16.chunk_by_state[3] == 128);

    const auto studio = ThermalProfile::for_hw_model("Mac17,9");
    CHECK(studio.machine_class == HostMachineClass::MacStudio);
    CHECK(studio.target_retention >= 0.98);
    CHECK(studio.chunk_by_state[0] == 1024);
    CHECK(studio.chunk_by_state[1] == 1024);
    CHECK(studio.chunk_by_state[2] == 512);
    CHECK(studio.chunk_by_state[3] == 256);
    CHECK(studio.max_pacing_delay_us < mbp16.max_pacing_delay_us);

    const auto mbp14 = ThermalProfile::for_hw_model("Mac17,6");
    CHECK(mbp14.machine_class == HostMachineClass::MacBookPro14);

    // Live host classification smoke check
    const auto host = query_host_hardware_info();
    CHECK(host.cpu_total_cores >= 1);
    CHECK(set_current_thread_qos(ThreadQoS::SuperCoreInteractive));
    CHECK(set_current_thread_qos(ThreadQoS::PerfCoreInitiated));
    CHECK(set_current_thread_qos(ThreadQoS::BackgroundUtility));

    std::cout << "[PASS] test_machine_profiles (host hw.model=" << host.hw_model
              << ", cores=" << host.cpu_total_cores << ")\n";
}

void test_chunk_stepping_and_hysteresis() {
    using namespace octoling;

    ThermalCruiseConfig cfg;
    cfg.hw_model_override = "Mac17,7"; // MBP 16"
    cfg.warmup_steps = 4;
    cfg.step_up_cooldown_steps_override = 4;
    cfg.step_up_cooldown_ms_override = 100;

    ThermalCruise cruise(cfg);
    CHECK(cruise.recommended_prefill_chunk(false) == 1024);
    CHECK(cruise.recommended_prefill_chunk(true, 256) == 256);

    uint64_t t_ms = 1000;
    // Warmup in Nominal: C stays 1024, pacing stays 0
    for (int i = 0; i < 6; ++i) {
        auto d = cruise.record_step({12.0, 12.0, 1, false, t_ms, ThermalState::Nominal});
        t_ms += 12;
        CHECK(d.prefill_chunk_size == 1024);
        CHECK(d.inter_step_pacing_us == 0);
    }

    // Immediate step-down Fair -> 512, Serious -> 256, Critical -> 128
    auto d_fair = cruise.record_step({12.5, 12.5, 1, false, t_ms, ThermalState::Fair});
    t_ms += 15;
    CHECK(d_fair.prefill_chunk_size == 512);
    CHECK(d_fair.inter_step_pacing_us > 0);
    CHECK(cruise.recommended_prefill_chunk(true, 256) == 256);

    auto d_serious = cruise.record_step({13.5, 13.5, 1, false, t_ms, ThermalState::Serious});
    t_ms += 15;
    CHECK(d_serious.prefill_chunk_size == 256);
    CHECK(d_serious.inter_step_pacing_us >= d_fair.inter_step_pacing_us);

    auto d_crit = cruise.record_step({15.0, 15.0, 1, false, t_ms, ThermalState::Critical});
    t_ms += 15;
    CHECK(d_crit.prefill_chunk_size == 128);
    CHECK(d_crit.inter_step_pacing_us >= d_serious.inter_step_pacing_us);
    CHECK(cruise.recommended_prefill_chunk(true, 256) == 128);

    // Return to Nominal: hysteresis prevents immediate jump back to 1024
    auto d_cool1 = cruise.record_step({12.0, 12.0, 1, false, t_ms, ThermalState::Nominal});
    t_ms += 20;
    CHECK(d_cool1.prefill_chunk_size == 128); // Still cooling

    // Advance past cooldown steps and cooldown ms: steps up one notch (128 -> 256 -> 512 -> 1024)
    for (int notch = 0; notch < 3; ++notch) {
        for (int s = 0; s < 5; ++s) {
            t_ms += 30;
            (void)cruise.record_step({12.0, 12.0, 1, false, t_ms, ThermalState::Nominal});
        }
    }
    CHECK(cruise.recommended_prefill_chunk(false) == 1024);

    const auto st = cruise.stats();
    CHECK(st.chunk_step_downs >= 3);
    CHECK(st.chunk_step_ups >= 3);
    CHECK(st.steps_per_state[0] > 0);
    CHECK(st.steps_per_state[1] > 0);
    CHECK(st.steps_per_state[2] > 0);
    CHECK(st.steps_per_state[3] > 0);

    std::cout << "[PASS] test_chunk_stepping_and_hysteresis\n";
}

void test_proactive_gpu_downclock_detection() {
    using namespace octoling;

    ThermalCruiseConfig cfg;
    cfg.hw_model_override = "Mac17,7";
    cfg.warmup_steps = 4;
    cfg.ema_alpha = 0.4;

    ThermalCruise cruise(cfg);
    uint64_t t_ms = 5000;
    for (int i = 0; i < 6; ++i) {
        (void)cruise.record_step({10.0, 10.0, 1, false, t_ms, ThermalState::Nominal});
        t_ms += 10;
    }

    // Simulate GPU frequency downclocking (+25% step latency) while OS still reports Nominal
    ThermalDecision last{};
    for (int i = 0; i < 10; ++i) {
        last = cruise.record_step({12.5, 12.5, 1, false, t_ms, ThermalState::Nominal});
        t_ms += 13;
    }
    CHECK(last.latency_drift_ratio > 1.15);
    CHECK(last.prefill_chunk_size < 1024); // Proactively stepped down C
    CHECK(last.inter_step_pacing_us > 0);  // PID activated early

    std::cout << "[PASS] test_proactive_gpu_downclock_detection (C=" << last.prefill_chunk_size
              << ", pacing_us=" << last.inter_step_pacing_us << ")\n";
}

void test_fixed_chunk_lock_tier4_replay() {
    using namespace octoling;

    ThermalCruiseConfig cfg;
    cfg.hw_model_override = "Mac17,7";
    cfg.lock_chunk_size = true;
    cfg.locked_chunk_size = 512;

    ThermalCruise cruise(cfg);
    CHECK(cruise.recommended_prefill_chunk(false) == 512);
    CHECK(cruise.recommended_prefill_chunk(true, 256) == 512);

    // Even under Critical thermal state, fixed-C lock holds 512 for 0-ULP replay determinism
    auto d = cruise.record_step({20.0, 20.0, 1, false, 1000, ThermalState::Critical});
    CHECK(d.prefill_chunk_size == 512);

    // Unlock and verify dynamic control resumes
    cruise.set_fixed_chunk_size(std::nullopt);
    auto d2 = cruise.record_step({20.0, 20.0, 1, false, 1020, ThermalState::Critical});
    CHECK(d2.prefill_chunk_size == 128);

    std::cout << "[PASS] test_fixed_chunk_lock_tier4_replay\n";
}

void test_zero_spin_pacer_and_wakeup() {
    using namespace octoling;

    ThermalCruiseConfig cfg;
    cfg.hw_model_override = "Mac17,7";
    cfg.max_pacing_delay_us_override = 25000; // 25 ms for measurable sleep test

    ThermalCruise cruise(cfg);
    // Drive Critical so PID emits a non-trivial sleep (~10-25 ms)
    for (int i = 0; i < 6; ++i) {
        (void)cruise.record_step({15.0, 15.0, 1, false, static_cast<uint64_t>(1000 + i * 20), ThermalState::Critical});
    }
    const uint32_t pacing_us = cruise.recommended_pacing_us();
    CHECK(pacing_us > 1000);

    // Measure wall sleep vs CPU utilization (must NOT busy-spin!)
    const auto t0 = std::chrono::steady_clock::now();
    const bool completed = cruise.pace_next_step();
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(completed);
    CHECK(elapsed_us >= static_cast<int64_t>(pacing_us / 2));

    // Verify immediate early wakeup via wake_pacer()
    ThermalCruiseConfig long_cfg;
    long_cfg.hw_model_override = "Mac17,7";
    long_cfg.max_pacing_delay_us_override = 500000; // 500 ms
    ThermalCruise long_cruise(long_cfg);
    for (int i = 0; i < 6; ++i) {
        (void)long_cruise.record_step({20.0, 20.0, 1, false, static_cast<uint64_t>(1000 + i * 20), ThermalState::Critical});
    }

    std::atomic<bool> woken{false};
    std::thread sleeper([&]() {
        const bool full = long_cruise.pace_next_step();
        woken.store(!full, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const auto wake_t0 = std::chrono::steady_clock::now();
    long_cruise.wake_pacer();
    sleeper.join();
    const auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - wake_t0).count();

    CHECK(woken.load(std::memory_order_acquire));
    CHECK(wake_ms < 100); // Woke immediately, did not wait out 500 ms!

    // Regression check: wake_pacer() called BEFORE pace_next_step() must not be lost
    long_cruise.wake_pacer();
    const auto prewake_t0 = std::chrono::steady_clock::now();
    const bool prewake_full = long_cruise.pace_next_step();
    const auto prewake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - prewake_t0).count();
    CHECK(!prewake_full);
    CHECK(prewake_ms < 50);

    const auto cpu = cruise.sample_cpu_telemetry();
    CHECK(cpu.total_cpu_cores >= 1);
    CHECK(cpu.host_cpu_percent < 50.0); // Sanity check (far below busy-spin 100%/core)

    std::cout << "[PASS] test_zero_spin_pacer_and_wakeup (slept=" << elapsed_us
              << " us, wake_latency=" << wake_ms << " ms, host_cpu=" << cpu.host_cpu_percent
              << "%, parked_cores=" << cpu.estimated_parked_cores << "/" << cpu.total_cpu_cores
              << ")\n";
}

void test_retention_targets_mbp16_vs_studio() {
    using namespace octoling;

    // MBP 16" (>= 90% sustained retention)
    ThermalCruiseConfig mbp_cfg;
    mbp_cfg.hw_model_override = "Mac17,7";
    mbp_cfg.warmup_steps = 8;
    ThermalCruise mbp(mbp_cfg);

    uint64_t t = 1000;
    for (int i = 0; i < 20; ++i) {
        (void)mbp.record_step({10.0, 10.0, 1, false, t, ThermalState::Nominal}); // 100 tok/s peak
        t += 10;
    }
    for (int i = 0; i < 40; ++i) {
        (void)mbp.record_step({10.6, 10.6, 1, false, t, ThermalState::Fair}); // ~94.3 tok/s sustained
        t += 11;
    }
    const auto mbp_stats = mbp.stats();
    CHECK(mbp_stats.current_retention_ratio >= 0.90);
    CHECK(mbp_stats.meets_retention_target());

    // Mac Studio (>= 98% sustained retention)
    ThermalCruiseConfig studio_cfg;
    studio_cfg.hw_model_override = "Mac17,9";
    studio_cfg.warmup_steps = 8;
    ThermalCruise studio(studio_cfg);
    t = 1000;
    for (int i = 0; i < 20; ++i) {
        (void)studio.record_step({10.0, 10.0, 1, false, t, ThermalState::Nominal});
        t += 10;
    }
    for (int i = 0; i < 40; ++i) {
        (void)studio.record_step({10.1, 10.1, 1, false, t, ThermalState::Fair}); // ~99.0% retention
        t += 10;
    }
    const auto studio_stats = studio.stats();
    CHECK(studio_stats.current_retention_ratio >= 0.98);
    CHECK(studio_stats.meets_retention_target());

    std::cout << "[PASS] test_retention_targets_mbp16_vs_studio (mbp16="
              << mbp_stats.current_retention_ratio * 100.0 << "%, studio="
              << studio_stats.current_retention_ratio * 100.0 << "%)\n";
}

} // namespace

int main() {
    test_machine_profiles();
    test_chunk_stepping_and_hysteresis();
    test_proactive_gpu_downclock_detection();
    test_fixed_chunk_lock_tier4_replay();
    test_zero_spin_pacer_and_wakeup();
    test_retention_targets_mbp16_vs_studio();

    if (g_failures > 0) {
        std::cerr << "test_thermal_cruise FAILED with " << g_failures << " errors.\n";
        return 1;
    }
    std::cout << "ALL test_thermal_cruise checks PASSED!\n";
    return 0;
}
