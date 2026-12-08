#include "octoling/metal4_hal.hpp"
#include "octoling/types.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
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

constexpr const char* kTestShaderSource = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifdef SAFE_MATH_BUILD
#pragma STDC FP_CONTRACT OFF
#endif

kernel void fma_check(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    device float* out     [[buffer(3)]],
    uint gid              [[thread_position_in_grid]])
{
    float p = a[gid] * b[gid];
    out[gid] = p + c[gid];
}

kernel void producer_k(
    device uint* mid     [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid             [[thread_position_in_grid]])
{
    if (gid < count) {
        mid[gid] = gid * 11u + 5u;
    }
}

kernel void consumer_k(
    device const uint* mid [[buffer(0)]],
    device uint* out       [[buffer(1)]],
    constant uint& count   [[buffer(2)]],
    uint gid               [[thread_position_in_grid]])
{
    if (gid < count) {
        out[gid] = mid[count - 1u - gid] ^ 0x5A5A5A5Au;
    }
}

struct Dims { int32_t M; int32_t N; int32_t K; };

kernel void matmul_int8_check(
    device const int8_t* A [[buffer(0)]],
    device const int8_t* B [[buffer(1)]],
    device int32_t* C      [[buffer(2)]],
    constant Dims& d       [[buffer(3)]],
    uint2 tgid             [[threadgroup_position_in_grid]])
{
    const int32_t m0 = int32_t(tgid.y) * 64;
    const int32_t n0 = int32_t(tgid.x) * 64;
    if (m0 >= d.M || n0 >= d.N) return;
    const int32_t mr = min(64, d.M - m0);
    const int32_t nr = min(64, d.N - n0);

    // Non-const element type required by Apple MPPTensorOpsMatMul2dImpl.h:6223
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(A) + int64_t(m0) * d.K,
        dextents<int32_t, 2>(d.K, mr),
        array<int32_t, 2>{1, d.K});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device int8_t*>(B) + int64_t(n0) * d.K,
        dextents<int32_t, 2>(d.K, nr),
        array<int32_t, 2>{1, d.K});
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(
        C + int64_t(m0) * d.N + n0,
        dextents<int32_t, 2>(nr, mr),
        array<int32_t, 2>{1, d.N});

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}
)MSL";

void test_model_config_and_types() {
    std::printf("[TEST] ModelConfig, alignment, host hardware, cache key...\n");

    static_assert(ModelConfig::d_model == 2304);
    static_assert(ModelConfig::n_layers == 24);
    static_assert(ModelConfig::n_visits == 48);
    static_assert(ModelConfig::total_visits(3) == 48);
    static_assert(ModelConfig::total_visits(1) == 24);
    static_assert(ModelConfig::n_heads == 24 && ModelConfig::n_kv_heads == 8 && ModelConfig::head_dim == 128);
    static_assert(ModelConfig::n_experts == 128 && ModelConfig::top_k == 8 && ModelConfig::d_ff == 1152);
    static_assert(ModelConfig::real_vocab_end == 200058);
    static_assert(ModelConfig::vocab_size == 201024);
    static_assert(ModelConfig::padded_vocab_size == 201088);
    static_assert(ModelConfig::eos_token_id == 200006);
    static_assert(ModelConfig::pad_token_id == 199999);
    static_assert(ModelConfig::image_token_id == 200054);
    static_assert(ModelConfig::final_logit_softcapping == 30.0f);
    static_assert(ModelConfig::mlp_gate_softcap == 4.0f);
    static_assert(ModelConfig::mlp_up_softcap == 25.0f);
    static_assert(ModelConfig::log_scaling_n_floor == 8192);
    static_assert(ModelConfig::visit_to_physical_layer(0) == 0);
    static_assert(ModelConfig::visit_to_physical_layer(5) == 5);
    static_assert(ModelConfig::visit_to_physical_layer(6) == 6);
    static_assert(ModelConfig::visit_to_physical_layer(17) == 17);
    static_assert(ModelConfig::visit_to_physical_layer(18) == 6);
    static_assert(MtpConfig::target_layer_ids == std::array<uint32_t, 4>{5, 23, 41, 48});
    static_assert(MtpConfig::in_visit_tap_post_ids == std::array<uint32_t, 3>{4, 22, 40});
    static_assert(MtpConfig::post_final_norm_tap_slot == 3);

    // Ensure sanitized shader names ("a/b" vs "a_b") cannot collide in compute_shader_cache_key
    {
        ShaderLibraryOptions o1;
        o1.name = "a/b";
        ShaderLibraryOptions o2;
        o2.name = "a_b";
        CHECK(compute_shader_cache_key("kernel void f(){}", o1, "applegpu_g17s") !=
                  compute_shader_cache_key("kernel void f(){}", o2, "applegpu_g17s"),
              "distinct shader names with identical sanitized prefix must not collide");
    }

    static_assert(ModelConfig::visit_to_physical_layer(30) == 6);
    static_assert(ModelConfig::visit_to_physical_layer(42) == 18);
    static_assert(ModelConfig::visit_to_physical_layer(47) == 23);
    static_assert(ModelConfig::visit_to_pass_index(5) == 0);
    static_assert(ModelConfig::visit_to_pass_index(6) == 0);
    static_assert(ModelConfig::visit_to_pass_index(18) == 1);
    static_assert(ModelConfig::visit_to_pass_index(30) == 2);
    static_assert(ModelConfig::visit_to_pass_index(42) == 0);
    static_assert(!ModelConfig::visit_uses_3_input_qkv(0));  // Prelude local L0
    static_assert(ModelConfig::visit_uses_3_input_qkv(5));   // Prelude global L5 -> 3-input even in Pass 1!
    static_assert(!ModelConfig::visit_uses_3_input_qkv(6));  // Core Pass 1 local L6
    static_assert(ModelConfig::visit_uses_3_input_qkv(11));  // Core Pass 1 global L11 -> 3-input!
    static_assert(ModelConfig::visit_uses_3_input_qkv(18));  // Core Pass 2 local L6 -> 3-input!
    static_assert(!ModelConfig::visit_uses_3_input_qkv(42)); // Coda local L18
    static_assert(ModelConfig::visit_uses_3_input_qkv(47));  // Coda global L23 -> 3-input!

    CHECK(align_up(1, kPageSize) == kPageSize, "align_up(1, 16K)");
    CHECK(align_up(kPageSize, kPageSize) == kPageSize, "align_up(16K, 16K)");
    CHECK(is_aligned(kPageSize * 3, kPageSize), "is_aligned(48K, 16K)");
    CHECK(!is_aligned(4096, kPageSize), "!is_aligned(4K, 16K)");

    // Machine classification
    CHECK(classify_machine_model("Mac17,7") == HostMachineClass::MacBookPro16, "Mac17,7 -> MBP 16");
    CHECK(classify_machine_model("Mac16,9") == HostMachineClass::MacStudio, "Mac16,9 -> Mac Studio");
    CHECK(classify_machine_model("UnknownModel") == HostMachineClass::Unknown, "Unknown model");

    // Live sysctl & thermal state
    HostHardwareInfo host = query_host_hardware_info();
    std::printf("  host.hw_model=%s cpu=%s cores=%u (%uS+%uP) mem=%.1f GiB page=%u B\n",
                host.hw_model.c_str(), host.cpu_brand.c_str(),
                host.cpu_total_cores, host.cpu_super_cores, host.cpu_perf_cores,
                static_cast<double>(host.physical_memory_bytes) / (1024.0 * 1024.0 * 1024.0),
                host.vm_page_size);
    CHECK(!host.hw_model.empty(), "hw.model non-empty");
    CHECK(host.cpu_total_cores >= 1, "cpu_total_cores >= 1");
    CHECK(host.vm_page_size == kPageSize, "16 KiB VM page size");
    CHECK(host.physical_memory_bytes > 0, "physical_memory_bytes > 0");

    ThermalState ts = query_system_thermal_state();
    CHECK(static_cast<uint8_t>(ts) <= static_cast<uint8_t>(ThermalState::Critical), "valid thermal state");

    // Shader cache key determinism + macro-order invariance
    ShaderLibraryOptions a = ShaderLibraryOptions::safe_defaults("k");
    a.preprocessor_macros.emplace_back("B", "2");
    a.preprocessor_macros.emplace_back("A", "1");

    ShaderLibraryOptions b = ShaderLibraryOptions::safe_defaults("k");
    b.preprocessor_macros.emplace_back("A", "1");
    b.preprocessor_macros.emplace_back("B", "2");

    ShaderLibraryOptions c = ShaderLibraryOptions::gemm_defaults("k");

    std::string ka = compute_shader_cache_key("kernel void f(){}", a, "applegpu_g17s");
    std::string kb = compute_shader_cache_key("kernel void f(){}", b, "applegpu_g17s");
    std::string kc = compute_shader_cache_key("kernel void f(){}", c, "applegpu_g17s");
    std::string kd = compute_shader_cache_key("kernel void g(){}", a, "applegpu_g17s");
    CHECK(ka == kb, "cache key macro-order invariant");
    CHECK(ka != kc, "cache key differs across mathMode");
    CHECK(ka != kd, "cache key differs across source");
}

void test_metal4_gpu_hal() {
    std::printf("[TEST] Metal4Device + full Metal 4.1 HAL...\n");
    auto dev_res = Metal4Device::create_default();
    if (!dev_res) {
        if (dev_res.error().code == ErrorCode::DeviceUnavailable) {
            std::printf("  [SKIP GPU] %s\n", dev_res.error().message.c_str());
            return;
        }
        CHECK(false, dev_res.error().message.c_str());
        return;
    }

    Metal4Device& dev = *dev_res;
    const DeviceInfo& info = dev.info();
    std::printf("  GPU=%s arch=%s workingSet=%.2f GiB maxBuf=%.2f GiB tsFreq=%.1f MHz Metal4=%d\n",
                info.name.c_str(), info.architecture_name.c_str(),
                static_cast<double>(info.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(info.max_buffer_length) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(info.timestamp_frequency_hz) / 1e6,
                info.supports_metal4 ? 1 : 0);

    CHECK(info.supports_metal4, "supports Metal 4");
    CHECK(info.has_unified_memory, "has unified memory");
    CHECK(info.max_threadgroup_memory_bytes == kMaxTGEMBytes, "32 KiB TGEM");
    CHECK(info.timestamp_frequency_hz > 0, "timestamp frequency > 0");

    // 1. Temp file for mmap + mlock + MTLIOCommandQueue tests
    std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "octoling_hal_test";
    std::filesystem::create_directories(tmp_dir);
    std::filesystem::path data_file = tmp_dir / "arena_test.bin";
    {
        std::vector<uint8_t> bytes(kPageSize * 2);
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
        }
        std::ofstream ofs(data_file, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    // Reject unaligned offset
    auto bad_map = dev.map_file_readonly(data_file, 4096, 4096, false, "bad");
    CHECK(!bad_map && bad_map.error().code == ErrorCode::AlignmentError, "reject unaligned mmap offset");

    // Zero-copy mmap + mlock
    auto mapped = dev.map_file_readonly(data_file, 0, kPageSize * 2, true, "arena0_mmap");
    CHECK(mapped.has_value(), mapped ? "ok" : mapped.error().message.c_str());
    if (mapped) {
        CHECK(mapped->gpu_address() != 0, "mmap buffer has GPU VA");
        CHECK(mapped->is_mlocked(), "mmap buffer is mlocked");
        const auto* ptr = static_cast<const uint8_t*>(mapped->contents());
        CHECK(ptr != nullptr && ptr[0] == 7 && ptr[100] == static_cast<uint8_t>((100 * 29 + 7) & 0xFF),
              "mmap contents exact");
    }

    // 2. Static untracked MTLHeap (automatic + placement)
    auto auto_heap = dev.create_heap(1024 * 1024, BufferStorageMode::Private, true, false, "scratch_heap");
    CHECK(auto_heap.has_value(), "create automatic untracked heap");
    if (auto_heap) {
        auto hb = auto_heap->alloc_buffer(65536, "scratch_slice");
        CHECK(hb.has_value() && hb->gpu_address() != 0, "suballocate from automatic heap");
    }
    auto place_heap = dev.create_heap(1024 * 1024, BufferStorageMode::Private, true, true, "kv_heap");
    CHECK(place_heap.has_value(), "create placement untracked heap");
    if (place_heap) {
        auto pb = place_heap->alloc_buffer_at(kPageSize, 0, "kv_page0");
        CHECK(pb.has_value() && pb->gpu_address() != 0, "placement alloc at offset 0");
    }

    // 3. Dual Shader Compiler + Binary Archive Cache
    CompilerConfig ccfg;
    ccfg.label = "hal_test_compiler";
    ccfg.archive_cache_dir = tmp_dir / "archives";
    ccfg.enable_binary_serialization = true;
    auto comp_res = dev.create_compiler(ccfg);
    CHECK(comp_res.has_value(), "create ShaderCompiler");
    if (!comp_res) return;

    auto safe_lib = comp_res->compile_source(kTestShaderSource, ShaderLibraryOptions::safe_defaults("hal_safe"));
    CHECK(safe_lib.has_value(), safe_lib ? "ok" : safe_lib.error().message.c_str());
    auto gemm_lib = comp_res->compile_source(kTestShaderSource, ShaderLibraryOptions::gemm_defaults("hal_gemm"));
    CHECK(gemm_lib.has_value(), gemm_lib ? "ok" : gemm_lib.error().message.c_str());
    if (!safe_lib || !gemm_lib) return;

    auto pso_fma_safe = comp_res->build_pipeline(*safe_lib, "fma_check");
    auto pso_fma_gemm = comp_res->build_pipeline(*gemm_lib, "fma_check");
    auto pso_prod = comp_res->build_pipeline(*safe_lib, "producer_k");
    auto pso_cons = comp_res->build_pipeline(*safe_lib, "consumer_k");

    PipelineOptions mm_opts;
    mm_opts.label = "matmul_int8_check";
    mm_opts.required_threads_per_threadgroup = {128, 1, 1};
    auto pso_mm = comp_res->build_pipeline(*gemm_lib, "matmul_int8_check", mm_opts);

    CHECK(pso_fma_safe && pso_fma_gemm && pso_prod && pso_cons && pso_mm, "all pipelines compiled");
    if (!pso_fma_safe || !pso_fma_gemm || !pso_prod || !pso_cons || !pso_mm) return;

    // Flush & reload archive from disk
    auto flush_st = comp_res->flush_archive_for_library(*gemm_lib);
    CHECK(flush_st.has_value(), flush_st ? "ok" : flush_st.error().message.c_str());
    auto comp2 = dev.create_compiler(ccfg);
    CHECK(comp2.has_value(), "second compiler for archive reload");
    if (comp2) {
        auto lib2 = comp2->compile_source(kTestShaderSource, ShaderLibraryOptions::gemm_defaults("hal_gemm"));
        CHECK(lib2.has_value(), "reload library with cached archive");
        if (lib2) {
            auto pso2 = comp2->build_pipeline(*lib2, "matmul_int8_check", mm_opts);
            CHECK(pso2.has_value(), "build pipeline via MTL4Archive lookup");
        }
    }

    // 4. Queue, ResidencySet, TripleBufferedCommandRing, CounterHeap, Barriers, Indirect Dispatch
    auto queue = dev.create_command_queue("hal_queue");
    auto ring = dev.create_command_ring(3, 8, "hal_ring");
    auto rs = dev.create_residency_set(32, "hal_rs");
    auto ts_heap = dev.create_timestamp_heap(16, "hal_ts");
    CHECK(queue && ring && rs && ts_heap, "command infra created");
    if (!queue || !ring || !rs || !ts_heap) return;

    auto bA = dev.alloc_buffer(64, BufferStorageMode::Shared, true, "fma_a");
    auto bB = dev.alloc_buffer(64, BufferStorageMode::Shared, true, "fma_b");
    auto bC = dev.alloc_buffer(64, BufferStorageMode::Shared, true, "fma_c");
    auto bOutSafe = dev.alloc_buffer(64, BufferStorageMode::Shared, true, "fma_out_safe");
    auto bOutGemm = dev.alloc_buffer(64, BufferStorageMode::Shared, true, "fma_out_gemm");

    const uint32_t bar_n = 65536;
    auto bMid = dev.alloc_buffer(bar_n * 4, BufferStorageMode::Shared, true, "bar_mid");
    auto bOut = dev.alloc_buffer(bar_n * 4, BufferStorageMode::Shared, true, "bar_out");
    auto bCnt = dev.alloc_buffer(16, BufferStorageMode::Shared, true, "bar_cnt");
    auto bInd = dev.alloc_buffer(16, BufferStorageMode::Shared, true, "indirect_args");

    const int32_t M = 64, N = 64, K = 64;
    auto bMA = dev.alloc_buffer(M * K, BufferStorageMode::Shared, true, "mm_a");
    auto bMB = dev.alloc_buffer(N * K, BufferStorageMode::Shared, true, "mm_b");
    auto bMC = dev.alloc_buffer(M * N * 4, BufferStorageMode::Shared, true, "mm_c");
    auto bMD = dev.alloc_buffer(16, BufferStorageMode::Shared, true, "mm_dims");

    CHECK(bA && bB && bC && bOutSafe && bOutGemm && bMid && bOut && bCnt && bInd && bMA && bMB && bMC && bMD,
          "all test buffers allocated");

    for (int i = 0; i < 16; ++i) {
        static_cast<float*>(bA->contents())[i] = 1.0f + std::ldexp(1.0f, -23);
        static_cast<float*>(bB->contents())[i] = 1.0f - std::ldexp(1.0f, -23);
        static_cast<float*>(bC->contents())[i] = -1.0f;
    }
    *static_cast<uint32_t*>(bCnt->contents()) = bar_n;
    auto* ind_args = static_cast<uint32_t*>(bInd->contents());
    ind_args[0] = bar_n / 256;
    ind_args[1] = 1;
    ind_args[2] = 1;

    auto* ma = static_cast<int8_t*>(bMA->contents());
    auto* mb = static_cast<int8_t*>(bMB->contents());
    for (int i = 0; i < M * K; ++i) ma[i] = static_cast<int8_t>((i % 5) - 2);
    for (int i = 0; i < N * K; ++i) mb[i] = static_cast<int8_t>(((i * 3) % 5) - 2);
    int32_t dims[3] = {M, N, K};
    std::memcpy(bMD->contents(), dims, sizeof(dims));

    for (const MetalBuffer* buf : {&*bA, &*bB, &*bC, &*bOutSafe, &*bOutGemm, &*bMid, &*bOut, &*bCnt, &*bInd,
                                   &*bMA, &*bMB, &*bMC, &*bMD}) {
        rs->add_buffer(*buf);
    }
    rs->commit();
    rs->request_residency();
    queue->add_residency_set(*rs);

    struct FeedbackState {
        std::atomic<bool> got_feedback{false};
        std::atomic<double> last_fb_ms{-1.0};
    };
    auto fb_state = std::make_shared<FeedbackState>();

    // Run 6 iterations across the 3-slot triple-buffered ring to test full wrap-around
    for (int iter = 0; iter < 6; ++iter) {
        auto slot_res = ring->acquire_and_begin(5000);
        CHECK(slot_res.has_value(), "acquire triple-buffered slot");
        if (!slot_res) break;
        auto* slot = *slot_res;

        auto enc_res = slot->command_buffer.compute_encoder();
        CHECK(enc_res.has_value(), "open compute encoder");
        if (!enc_res) break;
        auto& enc = *enc_res;

        enc.write_timestamp(*ts_heap, 0, TimestampGranularity::Relaxed);
        enc.set_argument_table(slot->argument_table);

        // Safe FMA test
        slot->argument_table.set_buffer(*bA, 0, 0);
        slot->argument_table.set_buffer(*bB, 0, 1);
        slot->argument_table.set_buffer(*bC, 0, 2);
        slot->argument_table.set_buffer(*bOutSafe, 0, 3);
        enc.set_pipeline(*pso_fma_safe);
        enc.dispatch_threadgroups({1, 1, 1}, {16, 1, 1});

        // Relaxed FMA test
        slot->argument_table.set_buffer(*bOutGemm, 0, 3);
        enc.set_pipeline(*pso_fma_gemm);
        enc.dispatch_threadgroups({1, 1, 1}, {16, 1, 1});

        // Producer -> intra-encoder barrier -> indirect Consumer
        slot->argument_table.set_buffer(*bMid, 0, 0);
        slot->argument_table.set_buffer(*bCnt, 0, 1);
        enc.set_pipeline(*pso_prod);
        enc.dispatch_threadgroups({bar_n / 256, 1, 1}, {256, 1, 1});

        enc.barrier(VisibilityOptions::Device);

        slot->argument_table.set_buffer(*bMid, 0, 0);
        slot->argument_table.set_buffer(*bOut, 0, 1);
        slot->argument_table.set_buffer(*bCnt, 0, 2);
        enc.set_pipeline(*pso_cons);
        enc.dispatch_threadgroups_indirect(bInd->gpu_address(), {256, 1, 1});

        // INT8xINT8 matmul2d
        slot->argument_table.set_buffer(*bMA, 0, 0);
        slot->argument_table.set_buffer(*bMB, 0, 1);
        slot->argument_table.set_buffer(*bMC, 0, 2);
        slot->argument_table.set_buffer(*bMD, 0, 3);
        enc.set_pipeline(*pso_mm);
        enc.dispatch_threadgroups({1, 1, 1}, {128, 1, 1});

        enc.write_timestamp(*ts_heap, 1, TimestampGranularity::Relaxed);
        enc.end_encoding();

        (void)ring->end_and_submit(*queue, *slot, [fb_state](const CommitFeedback& fb) {
            if (fb.ok()) {
                fb_state->last_fb_ms.store(fb.gpu_duration_ms(), std::memory_order_release);
                fb_state->got_feedback.store(true, std::memory_order_release);
            }
        });
    }

    CHECK(ring->wait_all(5000), "triple-buffered ring wait_all");

    const float safe_v = static_cast<const float*>(bOutSafe->contents())[0];
    const float gemm_v = static_cast<const float*>(bOutGemm->contents())[0];
    CHECK(safe_v == 0.0f, "SAFE_MATH_BUILD + FP_CONTRACT OFF produced exact 0.0f");
    CHECK(std::fabs(gemm_v + std::ldexp(1.0f, -46)) < 1e-18f, "Relaxed FMA contracted to -2^-46");

    uint32_t bar_err = 0;
    const auto* bar_out = static_cast<const uint32_t*>(bOut->contents());
    for (uint32_t i = 0; i < bar_n; ++i) {
        const uint32_t rev = bar_n - 1u - i;
        const uint32_t exp = (rev * 11u + 5u) ^ 0x5A5A5A5Au;
        if (bar_out[i] != exp) ++bar_err;
    }
    CHECK(bar_err == 0, "barrierAfterEncoderStages + indirect dispatch bit-exact");

    int32_t mm_err = 0;
    const auto* mc = static_cast<const int32_t*>(bMC->contents());
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            int32_t ref = 0;
            for (int k = 0; k < K; ++k) ref += int32_t(ma[r * K + k]) * int32_t(mb[c * K + k]);
            if (mc[r * N + c] != ref) ++mm_err;
        }
    }
    CHECK(mm_err == 0, "INT8xINT8->INT32 matmul2d bit-exact");

    auto ns = ts_heap->resolve_timestamps_ns(0, 2);
    auto dt_ms = ts_heap->resolve_delta_ms(0, 1);
    CHECK(ns.has_value() && ns->size() == 2 && (*ns)[1] >= (*ns)[0], "CounterHeap timestamps monotonic");
    CHECK(dt_ms.has_value() && *dt_ms >= 0.0, "CounterHeap delta_ms valid");
    std::printf("  GPU verified: safe=%.3e gemm=%.3e enc=%.3f ms feedback=%.3f ms (cb=%d)\n",
                safe_v, gemm_v, dt_ms ? *dt_ms : -1.0,
                fb_state->last_fb_ms.load(std::memory_order_acquire),
                fb_state->got_feedback.load(std::memory_order_acquire) ? 1 : 0);

    // 5. GPU-Direct NVMe I/O (MTLIOCommandQueue)
    auto ioq = dev.create_io_queue({});
    auto iof = dev.open_io_file(data_file);
    auto iobuf = dev.alloc_buffer(kPageSize, BufferStorageMode::Shared, true, "io_dst");
    CHECK(ioq && iof && iobuf, "MTLIOQueue + file handle created");
    if (ioq && iof && iobuf) {
        auto st = ioq->load_buffer_sync(*iof, kPageSize, *iobuf, 0, kPageSize);
        CHECK(st.has_value(), st ? "ok" : st.error().message.c_str());
        if (st && mapped) {
            const auto* a = static_cast<const uint8_t*>(mapped->contents()) + kPageSize;
            const auto* b = static_cast<const uint8_t*>(iobuf->contents());
            CHECK(std::memcmp(a, b, kPageSize) == 0, "MTLIOCommandQueue load matches mmap bytes");
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_model_config_and_types();
    test_metal4_gpu_hal();
    if (g_failures == 0) {
        std::printf("ALL HAL TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "HAL TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
