#pragma once

#include "octoling/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace octoling {

// -----------------------------------------------------------------------------
// Host Hardware & Thermal Queries (Pure C++23, Safe Without GPU)
// -----------------------------------------------------------------------------
struct HostHardwareInfo {
    std::string hw_model;
    std::string cpu_brand;
    HostMachineClass machine_class = HostMachineClass::Unknown;
    uint32_t cpu_total_cores = 0;
    uint32_t cpu_super_cores = 0;
    uint32_t cpu_perf_cores = 0;
    uint64_t physical_memory_bytes = 0;
    uint32_t vm_page_size = kPageSize;
    uint32_t cacheline_size = kCachelineSize;
    int64_t iogpu_wired_limit_mb = 0;
};

[[nodiscard]] HostHardwareInfo query_host_hardware_info();
[[nodiscard]] HostMachineClass classify_machine_model(std::string_view hw_model) noexcept;
[[nodiscard]] ThermalState query_system_thermal_state();

// Deterministic 64-bit FNV-1a hash helper (used for binary shader archive cache keys)
[[nodiscard]] uint64_t fnv1a_64(std::string_view data, uint64_t seed = 14695981039346656037ull) noexcept;
[[nodiscard]] std::string format_hex64(uint64_t value);

// -----------------------------------------------------------------------------
// Metal 4 Device Information
// -----------------------------------------------------------------------------
struct DeviceInfo {
    HostHardwareInfo host;
    std::string name;
    std::string architecture_name;
    uint64_t registry_id = 0;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t max_buffer_length = 0;
    uint64_t max_threadgroup_memory_bytes = 0;
    Size3D max_threads_per_threadgroup = {0, 0, 0};
    uint64_t timestamp_frequency_hz = 0;
    uint64_t timestamp_entry_size_bytes = 0;
    bool has_unified_memory = false;
    bool supports_apple10 = false;
    bool supports_apple11 = false;
    bool supports_metal3 = false;
    bool supports_metal4 = false;
    bool supports_dynamic_libraries = false;
    bool supports_function_pointers = false;
};

// Forward declarations
class Metal4Device;
class MetalBuffer;
class MetalHeap;
class ResidencySet;
class SharedEvent;
class CounterHeap;
class ShaderLibrary;
class ComputePipeline;
class ShaderCompiler;
class ArgumentTable;
class CommandAllocator;
class ComputeCommandEncoder;
class CommandBuffer;
class CommandQueue;
class TripleBufferedCommandRing;
class IOFileHandle;
class IOCommandBuffer;
class MetalIOQueue;

// -----------------------------------------------------------------------------
// MetalBuffer (Owns id<MTLBuffer>, Optional Zero-Copy mmap + mlock Lifetime)
// -----------------------------------------------------------------------------
class MetalBuffer {
public:
    struct Impl;

    MetalBuffer() noexcept;
    explicit MetalBuffer(std::unique_ptr<Impl> impl) noexcept;
    ~MetalBuffer();
    MetalBuffer(MetalBuffer&&) noexcept;
    MetalBuffer& operator=(MetalBuffer&&) noexcept;
    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] GPUAddress gpu_address() const noexcept;
    [[nodiscard]] void* contents() const noexcept;
    [[nodiscard]] size_t length() const noexcept;         // Actual MTLBuffer backing length
    [[nodiscard]] size_t logical_length() const noexcept; // Requested slice length (<= length)
    [[nodiscard]] BufferStorageMode storage_mode() const noexcept;
    [[nodiscard]] bool is_untracked() const noexcept;
    [[nodiscard]] bool is_mlocked() const noexcept;
    [[nodiscard]] std::string label() const;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// MetalHeap (Static Untracked Scratchpad / KV / Radix Pool)
// -----------------------------------------------------------------------------
class MetalHeap {
public:
    struct Impl;

    MetalHeap() noexcept;
    explicit MetalHeap(std::unique_ptr<Impl> impl) noexcept;
    ~MetalHeap();
    MetalHeap(MetalHeap&&) noexcept;
    MetalHeap& operator=(MetalHeap&&) noexcept;
    MetalHeap(const MetalHeap&) = delete;
    MetalHeap& operator=(const MetalHeap&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] size_t used_size() const noexcept;
    [[nodiscard]] size_t max_available_size(size_t alignment = kPageSize) const noexcept;
    [[nodiscard]] BufferStorageMode storage_mode() const noexcept;
    [[nodiscard]] bool is_placement() const noexcept;
    [[nodiscard]] bool is_untracked() const noexcept;
    [[nodiscard]] std::string label() const;

    // Automatic heap suballocation (requires placement == false)
    [[nodiscard]] Result<MetalBuffer> alloc_buffer(size_t bytes, std::string_view label = {});

    // Placement heap suballocation at explicit offset (requires placement == true)
    [[nodiscard]] Result<MetalBuffer> alloc_buffer_at(size_t bytes, size_t offset, std::string_view label = {});

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// ResidencySet (Permanent MTLResidencySet for Whole-Model & KV Residency)
// -----------------------------------------------------------------------------
class ResidencySet {
public:
    struct Impl;

    ResidencySet() noexcept;
    explicit ResidencySet(std::unique_ptr<Impl> impl) noexcept;
    ~ResidencySet();
    ResidencySet(ResidencySet&&) noexcept;
    ResidencySet& operator=(ResidencySet&&) noexcept;
    ResidencySet(const ResidencySet&) = delete;
    ResidencySet& operator=(const ResidencySet&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    void add_buffer(const MetalBuffer& buffer);
    void add_heap(const MetalHeap& heap);
    void remove_buffer(const MetalBuffer& buffer);
    void remove_heap(const MetalHeap& heap);
    void remove_all();

    void commit();
    void request_residency();
    void end_residency();

    [[nodiscard]] size_t allocation_count() const noexcept;
    [[nodiscard]] uint64_t allocated_size() const noexcept;
    [[nodiscard]] std::string label() const;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// SharedEvent (Queue-Level GPU<->GPU & GPU<->CPU Synchronization)
// -----------------------------------------------------------------------------
class SharedEvent {
public:
    struct Impl;

    SharedEvent() noexcept;
    explicit SharedEvent(std::unique_ptr<Impl> impl) noexcept;
    ~SharedEvent();
    SharedEvent(SharedEvent&&) noexcept;
    SharedEvent& operator=(SharedEvent&&) noexcept;
    SharedEvent(const SharedEvent&) = delete;
    SharedEvent& operator=(const SharedEvent&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] uint64_t signaled_value() const noexcept;
    void set_signaled_value(uint64_t value) noexcept;

    // Blocks CPU thread cleanly (zero spin) until event >= value or timeout expires.
    [[nodiscard]] bool wait_until_signaled(uint64_t value, uint64_t timeout_ms) const noexcept;

    // Registers an async callback on MTLSharedEventListener.sharedListener.
    void notify_at_value(uint64_t value, std::function<void(uint64_t)> callback) const;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// CounterHeap (Metal 4 Encoder-Boundary GPU Timestamps via MTL4CounterHeap)
// -----------------------------------------------------------------------------
class CounterHeap {
public:
    struct Impl;

    CounterHeap() noexcept;
    explicit CounterHeap(std::unique_ptr<Impl> impl) noexcept;
    ~CounterHeap();
    CounterHeap(CounterHeap&&) noexcept;
    CounterHeap& operator=(CounterHeap&&) noexcept;
    CounterHeap(const CounterHeap&) = delete;
    CounterHeap& operator=(const CounterHeap&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] size_t count() const noexcept;
    [[nodiscard]] uint64_t timestamp_frequency_hz() const noexcept;

    void invalidate(size_t start, size_t count);

    [[nodiscard]] Result<std::vector<uint64_t>> resolve_timestamps_ticks(size_t start, size_t count) const;
    [[nodiscard]] Result<std::vector<uint64_t>> resolve_timestamps_ns(size_t start, size_t count) const;
    [[nodiscard]] Result<double> resolve_delta_ms(size_t start_index, size_t end_index) const;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Dual Runtime Shader Compiler + MTL4Archive Binary Disk Cache
// -----------------------------------------------------------------------------
struct CompilerConfig {
    std::string label = "octoling_compiler";
    std::filesystem::path archive_cache_dir; // Optional disk cache directory for .mtl4archive files
    bool enable_binary_serialization = true;
};

struct ShaderLibraryOptions {
    std::string name;
    MathMode math_mode = MathMode::Relaxed;
    LanguageVersion language_version = LanguageVersion::MSL_4_1;
    bool fallback_to_msl_4_0 = true;
    bool precise_fp_functions = false;
    bool preserve_invariance = false;
    std::vector<std::pair<std::string, std::string>> preprocessor_macros;

    // Safe build preset: MTLMathModeSafe + Precise FP + SAFE_MATH_BUILD=1 (for #pragma STDC FP_CONTRACT OFF)
    [[nodiscard]] static ShaderLibraryOptions safe_defaults(std::string name = "inkling_safe") {
        ShaderLibraryOptions opts;
        opts.name = std::move(name);
        opts.math_mode = MathMode::Safe;
        opts.language_version = LanguageVersion::MSL_4_1;
        opts.fallback_to_msl_4_0 = true;
        opts.precise_fp_functions = true;
        opts.preprocessor_macros.emplace_back("SAFE_MATH_BUILD", "1");
        return opts;
    }

    // GEMM / Relaxed build preset: MTLMathModeRelaxed + Fast FP
    [[nodiscard]] static ShaderLibraryOptions gemm_defaults(std::string name = "inkling_gemm") {
        ShaderLibraryOptions opts;
        opts.name = std::move(name);
        opts.math_mode = MathMode::Relaxed;
        opts.language_version = LanguageVersion::MSL_4_1;
        opts.fallback_to_msl_4_0 = true;
        opts.precise_fp_functions = false;
        return opts;
    }
};

struct PipelineOptions {
    std::string label;
    // MANDATORY for CooperativeTensor / matmul2d kernels (e.g. {128, 1, 1} for execution_simdgroups<4>)
    Size3D required_threads_per_threadgroup = {0, 0, 0};
    uint32_t max_total_threads_per_threadgroup = 0;
    bool tg_size_multiple_of_exec_width = false;
    bool optimize_for_persistent_kernel = false; // macOS 27.0+ hint
};

[[nodiscard]] std::string compute_shader_cache_key(
    std::string_view source,
    const ShaderLibraryOptions& opts,
    std::string_view architecture_name);

class ShaderLibrary {
public:
    struct Impl;

    ShaderLibrary() noexcept;
    explicit ShaderLibrary(std::unique_ptr<Impl> impl) noexcept;
    ~ShaderLibrary();
    ShaderLibrary(ShaderLibrary&&) noexcept;
    ShaderLibrary& operator=(ShaderLibrary&&) noexcept;
    ShaderLibrary(const ShaderLibrary&) = delete;
    ShaderLibrary& operator=(const ShaderLibrary&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] std::string name() const;
    [[nodiscard]] std::string cache_key() const;
    [[nodiscard]] LanguageVersion effective_language_version() const noexcept;
    [[nodiscard]] MathMode math_mode() const noexcept;
    [[nodiscard]] std::vector<std::string> function_names() const;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

class ComputePipeline {
public:
    struct Impl;

    ComputePipeline() noexcept;
    explicit ComputePipeline(std::unique_ptr<Impl> impl) noexcept;
    ~ComputePipeline();
    ComputePipeline(ComputePipeline&&) noexcept;
    ComputePipeline& operator=(ComputePipeline&&) noexcept;
    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] uint32_t thread_execution_width() const noexcept;
    [[nodiscard]] uint32_t max_total_threads_per_threadgroup() const noexcept;
    [[nodiscard]] size_t static_threadgroup_memory_length() const noexcept;
    [[nodiscard]] std::string label() const;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

class ShaderCompiler {
public:
    struct Impl;

    ShaderCompiler() noexcept;
    explicit ShaderCompiler(std::unique_ptr<Impl> impl) noexcept;
    ~ShaderCompiler();
    ShaderCompiler(ShaderCompiler&&) noexcept;
    ShaderCompiler& operator=(ShaderCompiler&&) noexcept;
    ShaderCompiler(const ShaderCompiler&) = delete;
    ShaderCompiler& operator=(const ShaderCompiler&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] Result<ShaderLibrary> compile_source(
        std::string_view source,
        const ShaderLibraryOptions& opts);

    [[nodiscard]] Result<ShaderLibrary> compile_file(
        const std::filesystem::path& path,
        const ShaderLibraryOptions& opts);

    [[nodiscard]] Result<ComputePipeline> build_pipeline(
        const ShaderLibrary& library,
        std::string_view function_name,
        const PipelineOptions& opts = {});

    // Persists serialized pipeline binaries for the given library cache key to <cache_dir>/<key>.mtl4archive
    [[nodiscard]] Status flush_archive_for_library(const ShaderLibrary& library);

    // Persists serialized pipeline binaries to an explicit file path
    [[nodiscard]] Status flush_archive_to_path(const std::filesystem::path& archive_path);

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Metal 4 Command Execution: ArgumentTable, Allocator, Encoder, Buffer, Queue
// -----------------------------------------------------------------------------
class ArgumentTable {
public:
    struct Impl;

    ArgumentTable() noexcept;
    explicit ArgumentTable(std::unique_ptr<Impl> impl) noexcept;
    ~ArgumentTable();
    ArgumentTable(ArgumentTable&&) noexcept;
    ArgumentTable& operator=(ArgumentTable&&) noexcept;
    ArgumentTable(const ArgumentTable&) = delete;
    ArgumentTable& operator=(const ArgumentTable&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] uint32_t max_buffer_bind_count() const noexcept;

    void set_address(GPUAddress gpu_address, uint32_t binding_index);
    void set_buffer(const MetalBuffer& buffer, size_t byte_offset, uint32_t binding_index);
    void set_resource(uint64_t resource_id, uint32_t binding_index);

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

class CommandAllocator {
public:
    struct Impl;

    CommandAllocator() noexcept;
    explicit CommandAllocator(std::unique_ptr<Impl> impl) noexcept;
    ~CommandAllocator();
    CommandAllocator(CommandAllocator&&) noexcept;
    CommandAllocator& operator=(CommandAllocator&&) noexcept;
    CommandAllocator(const CommandAllocator&) = delete;
    CommandAllocator& operator=(const CommandAllocator&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    void reset();
    [[nodiscard]] uint64_t allocated_size() const noexcept;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

class ComputeCommandEncoder {
public:
    struct Impl;

    ComputeCommandEncoder() noexcept;
    explicit ComputeCommandEncoder(std::unique_ptr<Impl> impl) noexcept;
    ~ComputeCommandEncoder(); // Auto-ends encoding if still open
    ComputeCommandEncoder(ComputeCommandEncoder&&) noexcept;
    ComputeCommandEncoder& operator=(ComputeCommandEncoder&&) noexcept;
    ComputeCommandEncoder(const ComputeCommandEncoder&) = delete;
    ComputeCommandEncoder& operator=(const ComputeCommandEncoder&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    void set_argument_table(const ArgumentTable& table);
    void set_pipeline(const ComputePipeline& pipeline);
    void set_threadgroup_memory_length(size_t bytes, uint32_t index);

    void dispatch_threadgroups(Size3D threadgroups_per_grid, Size3D threads_per_threadgroup);
    void dispatch_threads(Size3D threads_per_grid, Size3D threads_per_threadgroup);

    // indirect_buffer_addr MUST be 4-byte aligned and match MTLDispatchThreadgroupsIndirectArguments
    void dispatch_threadgroups_indirect(GPUAddress indirect_buffer_addr, Size3D threads_per_threadgroup);

    // Intra-encoder RAW / indirect-dispatch barrier:
    // barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:
    void barrier(VisibilityOptions visibility = VisibilityOptions::Device);
    void barrier_stages(PipelineStage after_stages,
                        PipelineStage before_stages,
                        VisibilityOptions visibility = VisibilityOptions::Device);

    void copy_buffer(const MetalBuffer& src, size_t src_offset,
                     const MetalBuffer& dst, size_t dst_offset,
                     size_t bytes);
    void fill_buffer(const MetalBuffer& dst, size_t offset, size_t bytes, uint8_t value);

    // Encoder-boundary timestamp sampling (use Relaxed for zero-overhead telemetry)
    void write_timestamp(const CounterHeap& heap,
                         size_t index,
                         TimestampGranularity granularity = TimestampGranularity::Relaxed);

    void push_debug_group(std::string_view label);
    void pop_debug_group();
    void insert_debug_signpost(std::string_view label);

    void end_encoding();

private:
    std::unique_ptr<Impl> impl_;
};

class CommandBuffer {
public:
    struct Impl;

    CommandBuffer() noexcept;
    explicit CommandBuffer(std::unique_ptr<Impl> impl) noexcept;
    ~CommandBuffer();
    CommandBuffer(CommandBuffer&&) noexcept;
    CommandBuffer& operator=(CommandBuffer&&) noexcept;
    CommandBuffer(const CommandBuffer&) = delete;
    CommandBuffer& operator=(const CommandBuffer&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    void begin(CommandAllocator& allocator);
    void end();

    void use_residency_set(const ResidencySet& residency_set);
    [[nodiscard]] Result<ComputeCommandEncoder> compute_encoder();

    void write_timestamp(const CounterHeap& heap, size_t index);
    void resolve_counter_heap(const CounterHeap& heap,
                              size_t start,
                              size_t count,
                              GPUAddress dst_buffer_addr,
                              uint64_t dst_length = ~0ull);

    void push_debug_group(std::string_view label);
    void pop_debug_group();

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

struct CommitFeedback {
    double gpu_start_time_s = 0.0;
    double gpu_end_time_s = 0.0;
    std::string error_message;

    [[nodiscard]] double gpu_duration_ms() const noexcept {
        return (gpu_end_time_s > gpu_start_time_s) ? (gpu_end_time_s - gpu_start_time_s) * 1e3 : 0.0;
    }

    [[nodiscard]] bool ok() const noexcept { return error_message.empty(); }
};

class CommandQueue {
public:
    struct Impl;

    CommandQueue() noexcept;
    explicit CommandQueue(std::unique_ptr<Impl> impl) noexcept;
    ~CommandQueue();
    CommandQueue(CommandQueue&&) noexcept;
    CommandQueue& operator=(CommandQueue&&) noexcept;
    CommandQueue(const CommandQueue&) = delete;
    CommandQueue& operator=(const CommandQueue&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    void add_residency_set(const ResidencySet& residency_set);
    void remove_residency_set(const ResidencySet& residency_set);

    void commit(std::span<CommandBuffer* const> command_buffers,
                std::function<void(const CommitFeedback&)> feedback_cb = {});
    void commit_one(CommandBuffer& command_buffer,
                    std::function<void(const CommitFeedback&)> feedback_cb = {});

    void signal_event(const SharedEvent& event, uint64_t value);
    void wait_for_event(const SharedEvent& event, uint64_t value);

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Triple-Buffered MTL4CommandAllocator Ring (Zero-Stall Pre-Encoding on Super Core #0)
// -----------------------------------------------------------------------------
class TripleBufferedCommandRing {
public:
    struct Slot {
        size_t index = 0;
        CommandAllocator allocator;
        CommandBuffer command_buffer;
        ArgumentTable argument_table;
        uint64_t in_flight_value = 0;
        bool open = false;
    };

    TripleBufferedCommandRing() noexcept = default;
    TripleBufferedCommandRing(std::vector<Slot> slots, SharedEvent fence_event) noexcept;
    ~TripleBufferedCommandRing();
    TripleBufferedCommandRing(TripleBufferedCommandRing&&) noexcept = default;
    TripleBufferedCommandRing& operator=(TripleBufferedCommandRing&& other) noexcept;
    TripleBufferedCommandRing(const TripleBufferedCommandRing&) = delete;
    TripleBufferedCommandRing& operator=(const TripleBufferedCommandRing&) = delete;

    [[nodiscard]] size_t depth() const noexcept { return slots_.size(); }
    [[nodiscard]] const SharedEvent& fence_event() const noexcept { return fence_event_; }

    // Waits for the oldest ring slot to complete on the GPU, resets its allocator, and begins encoding.
    [[nodiscard]] Result<Slot*> acquire_and_begin(uint64_t timeout_ms = 5000);

    // Ends the slot's command buffer, commits it on queue, and signals the ring's SharedEvent.
    [[nodiscard]] uint64_t end_and_submit(
        CommandQueue& queue,
        Slot& slot,
        std::function<void(const CommitFeedback&)> feedback_cb = {});

    // Waits until all in-flight submissions in the ring have finished.
    [[nodiscard]] bool wait_all(uint64_t timeout_ms = 5000) const noexcept;

private:
    std::vector<Slot> slots_;
    SharedEvent fence_event_;
    size_t cursor_ = 0;
    uint64_t next_signal_value_ = 0;
};

// -----------------------------------------------------------------------------
// GPU-Direct NVMe I/O (MTLIOCommandQueue + MTLIOFileHandle)
// -----------------------------------------------------------------------------
enum class IOPriority : uint8_t {
    High = 0,
    Normal = 1,
    Low = 2,
};

struct IOQueueConfig {
    std::string label = "octoling_io";
    IOPriority priority = IOPriority::High;
    bool concurrent = true;
    uint32_t max_commands_in_flight = 0; // 0 = system default max
    uint32_t max_command_buffer_count = 64;
};

enum class IOStatus : uint8_t {
    Pending = 0,
    Cancelled = 1,
    Error = 2,
    Complete = 3,
};

class IOFileHandle {
public:
    struct Impl;

    IOFileHandle() noexcept;
    explicit IOFileHandle(std::unique_ptr<Impl> impl) noexcept;
    ~IOFileHandle();
    IOFileHandle(IOFileHandle&&) noexcept;
    IOFileHandle& operator=(IOFileHandle&&) noexcept;
    IOFileHandle(const IOFileHandle&) = delete;
    IOFileHandle& operator=(const IOFileHandle&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

class IOCommandBuffer {
public:
    struct Impl;

    IOCommandBuffer() noexcept;
    explicit IOCommandBuffer(std::unique_ptr<Impl> impl) noexcept;
    ~IOCommandBuffer();
    IOCommandBuffer(IOCommandBuffer&&) noexcept;
    IOCommandBuffer& operator=(IOCommandBuffer&&) noexcept;
    IOCommandBuffer(const IOCommandBuffer&) = delete;
    IOCommandBuffer& operator=(const IOCommandBuffer&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    void load_buffer(const IOFileHandle& file,
                     size_t file_offset,
                     const MetalBuffer& dst,
                     size_t dst_offset,
                     size_t bytes);
    void add_barrier();
    void wait_for_event(const SharedEvent& event, uint64_t value);
    void signal_event(const SharedEvent& event, uint64_t value);
    void commit();
    void wait_until_completed();

    [[nodiscard]] IOStatus status() const noexcept;
    [[nodiscard]] std::string error_message() const;

private:
    std::unique_ptr<Impl> impl_;
};

class MetalIOQueue {
public:
    struct Impl;

    MetalIOQueue() noexcept;
    explicit MetalIOQueue(std::unique_ptr<Impl> impl) noexcept;
    ~MetalIOQueue();
    MetalIOQueue(MetalIOQueue&&) noexcept;
    MetalIOQueue& operator=(MetalIOQueue&&) noexcept;
    MetalIOQueue(const MetalIOQueue&) = delete;
    MetalIOQueue& operator=(const MetalIOQueue&) = delete;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] Result<IOCommandBuffer> begin_batch();
    void enqueue_barrier();

    // Convenience synchronous single-range GPU-direct load
    [[nodiscard]] Status load_buffer_sync(const IOFileHandle& file,
                                          size_t file_offset,
                                          const MetalBuffer& dst,
                                          size_t dst_offset,
                                          size_t bytes);

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Metal4Device (Root HAL Entry Point)
// -----------------------------------------------------------------------------
class Metal4Device {
public:
    struct Impl;

    Metal4Device() noexcept;
    explicit Metal4Device(std::unique_ptr<Impl> impl) noexcept;
    ~Metal4Device();
    Metal4Device(Metal4Device&&) noexcept;
    Metal4Device& operator=(Metal4Device&&) noexcept;
    Metal4Device(const Metal4Device&) = delete;
    Metal4Device& operator=(const Metal4Device&) = delete;

    [[nodiscard]] static Result<Metal4Device> create_default();

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] const DeviceInfo& info() const noexcept;
    [[nodiscard]] ThermalState query_thermal_state() const noexcept;
    [[nodiscard]] uint64_t current_allocated_size() const noexcept;

    // Memory allocation & zero-copy mmap / mlock
    [[nodiscard]] Result<MetalBuffer> alloc_buffer(
        size_t bytes,
        BufferStorageMode mode = BufferStorageMode::Shared,
        bool untracked = true,
        std::string_view label = {});

    // Zero-copy mmap of a file region into GPU address space.
    // offset MUST be 16 KiB-aligned. If length == 0, maps to EOF.
    // Backing mapping length is rounded up to 16 KiB for Metal newBufferWithBytesNoCopy:.
    [[nodiscard]] Result<MetalBuffer> map_file_readonly(
        const std::filesystem::path& path,
        size_t offset = 0,
        size_t length = 0,
        bool mlock_pages = false,
        std::string_view label = {});

    // Wraps caller-provided 16 KiB-aligned memory with zero copy.
    [[nodiscard]] Result<MetalBuffer> wrap_external_memory_nocopy(
        void* aligned_ptr,
        size_t aligned_bytes,
        std::function<void(void*, size_t)> deallocator = {},
        bool untracked = true,
        std::string_view label = {});

    // Static untracked MTLHeap pool (Scratchpad 0.35 GB, KV slabs, Hot RAM Radix pool)
    [[nodiscard]] Result<MetalHeap> create_heap(
        size_t bytes,
        BufferStorageMode mode = BufferStorageMode::Private,
        bool untracked = true,
        bool placement = false,
        std::string_view label = {});

    // Permanent residency set
    [[nodiscard]] Result<ResidencySet> create_residency_set(
        size_t initial_capacity = 64,
        std::string_view label = {});

    // Synchronization & Telemetry
    [[nodiscard]] Result<SharedEvent> create_shared_event(std::string_view label = {});
    [[nodiscard]] Result<CounterHeap> create_timestamp_heap(size_t count, std::string_view label = {});

    // Compiler & Command Infrastructure
    [[nodiscard]] Result<ShaderCompiler> create_compiler(const CompilerConfig& cfg = {});
    [[nodiscard]] Result<CommandQueue> create_command_queue(std::string_view label = {});
    [[nodiscard]] Result<CommandAllocator> create_command_allocator(std::string_view label = {});
    [[nodiscard]] Result<CommandBuffer> create_command_buffer(std::string_view label = {});
    [[nodiscard]] Result<ArgumentTable> create_argument_table(
        uint32_t max_buffers = 31,
        uint32_t max_textures = 0,
        uint32_t max_samplers = 0,
        std::string_view label = {});

    // Convenience triple-buffered command ring (3x Allocator + CommandBuffer + ArgumentTable + SharedEvent)
    [[nodiscard]] Result<TripleBufferedCommandRing> create_command_ring(
        size_t ring_depth = 3,
        uint32_t max_buffers = 31,
        std::string_view label = {});

    // GPU-Direct NVMe I/O
    [[nodiscard]] Result<MetalIOQueue> create_io_queue(const IOQueueConfig& cfg = {});
    [[nodiscard]] Result<IOFileHandle> open_io_file(const std::filesystem::path& path);

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace octoling
