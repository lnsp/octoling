#include "hal_internal.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace octoling {

namespace {

std::string read_sysctl_string(const char* name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) {
        return {};
    }
    std::string out(len, '\0');
    if (sysctlbyname(name, out.data(), &len, nullptr, 0) != 0) {
        return {};
    }
    while (!out.empty() && out.back() == '\0') {
        out.pop_back();
    }
    return out;
}

template <typename T>
T read_sysctl_int(const char* name, T default_val = 0) {
    T val = default_val;
    size_t len = sizeof(T);
    if (sysctlbyname(name, &val, &len, nullptr, 0) != 0) {
        return default_val;
    }
    return val;
}

} // namespace

// -----------------------------------------------------------------------------
// Host Hardware, Thermal & Hash Utilities
// -----------------------------------------------------------------------------
HostMachineClass classify_machine_model(std::string_view hw_model) noexcept {
    // Apple Silicon MacBook Pro 16" models (M2/M3/M4/M5 Max)
    if (hw_model == "Mac17,7" || hw_model == "Mac16,5" || hw_model == "Mac16,7" ||
        hw_model == "Mac15,7" || hw_model == "Mac15,9" || hw_model == "Mac15,11" ||
        hw_model == "Mac14,6" || hw_model == "Mac14,10") {
        return HostMachineClass::MacBookPro16;
    }
    // Apple Silicon MacBook Pro 14" models
    if (hw_model == "Mac17,6" || hw_model == "Mac16,6" || hw_model == "Mac16,8" ||
        hw_model == "Mac15,6" || hw_model == "Mac15,8" || hw_model == "Mac15,10" ||
        hw_model == "Mac14,5" || hw_model == "Mac14,9") {
        return HostMachineClass::MacBookPro14;
    }
    // Apple Silicon Mac Studio models (M1/M2/M3/M4/M5 Ultra/Max)
    if (hw_model == "Mac17,9" || hw_model == "Mac17,10" || hw_model == "Mac16,9" ||
        hw_model == "Mac15,14" || hw_model == "Mac14,13" || hw_model == "Mac14,14" ||
        hw_model == "Mac13,1" || hw_model == "Mac13,2") {
        return HostMachineClass::MacStudio;
    }
    return HostMachineClass::Unknown;
}

HostHardwareInfo query_host_hardware_info() {
    HostHardwareInfo info;
    info.hw_model = read_sysctl_string("hw.model");
    info.cpu_brand = read_sysctl_string("machdep.cpu.brand_string");
    info.machine_class = classify_machine_model(info.hw_model);
    info.cpu_total_cores = read_sysctl_int<uint32_t>("hw.ncpu", 0);
    info.cpu_super_cores = read_sysctl_int<uint32_t>("hw.perflevel0.physicalcpu", 0);
    info.cpu_perf_cores = read_sysctl_int<uint32_t>("hw.perflevel1.physicalcpu", 0);
    info.physical_memory_bytes = read_sysctl_int<uint64_t>("hw.memsize", 0);
    info.vm_page_size = read_sysctl_int<uint32_t>("hw.pagesize", static_cast<uint32_t>(kPageSize));
    info.cacheline_size = read_sysctl_int<uint32_t>("hw.cachelinesize", static_cast<uint32_t>(kCachelineSize));
    info.iogpu_wired_limit_mb = read_sysctl_int<int64_t>("iogpu.wired_limit_mb", 0);
    return info;
}

ThermalState query_system_thermal_state() {
    @autoreleasepool {
        NSProcessInfoThermalState state = [[NSProcessInfo processInfo] thermalState];
        switch (state) {
            case NSProcessInfoThermalStateNominal:  return ThermalState::Nominal;
            case NSProcessInfoThermalStateFair:     return ThermalState::Fair;
            case NSProcessInfoThermalStateSerious:  return ThermalState::Serious;
            case NSProcessInfoThermalStateCritical: return ThermalState::Critical;
        }
        return ThermalState::Nominal;
    }
}

uint64_t fnv1a_64(std::string_view data, uint64_t seed) noexcept {
    constexpr uint64_t kPrime = 1099511628211ull;
    uint64_t h = seed;
    for (unsigned char c : data) {
        h ^= static_cast<uint64_t>(c);
        h *= kPrime;
    }
    return h;
}

std::string format_hex64(uint64_t value) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return std::string(buf, 16);
}

// -----------------------------------------------------------------------------
// MetalBuffer
// -----------------------------------------------------------------------------
MetalBuffer::MetalBuffer() noexcept = default;
MetalBuffer::MetalBuffer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
MetalBuffer::~MetalBuffer() = default;
MetalBuffer::MetalBuffer(MetalBuffer&&) noexcept = default;
MetalBuffer& MetalBuffer::operator=(MetalBuffer&&) noexcept = default;

bool MetalBuffer::valid() const noexcept {
    return impl_ && impl_->buffer != nil;
}

GPUAddress MetalBuffer::gpu_address() const noexcept {
    return valid() ? static_cast<GPUAddress>(impl_->buffer.gpuAddress) : 0;
}

void* MetalBuffer::contents() const noexcept {
    if (!valid() || impl_->storage_mode != BufferStorageMode::Shared) {
        return nullptr;
    }
    return impl_->buffer.contents;
}

size_t MetalBuffer::length() const noexcept {
    return valid() ? static_cast<size_t>(impl_->buffer.length) : 0;
}

size_t MetalBuffer::logical_length() const noexcept {
    return valid() ? impl_->logical_length : 0;
}

BufferStorageMode MetalBuffer::storage_mode() const noexcept {
    return valid() ? impl_->storage_mode : BufferStorageMode::Shared;
}

bool MetalBuffer::is_untracked() const noexcept {
    return valid() ? impl_->untracked : false;
}

bool MetalBuffer::is_mlocked() const noexcept {
    return valid() ? impl_->mlocked : false;
}

std::string MetalBuffer::label() const {
    if (!valid()) return {};
    @autoreleasepool {
        return from_nsstring(impl_->buffer.label);
    }
}

// -----------------------------------------------------------------------------
// MetalHeap
// -----------------------------------------------------------------------------
MetalHeap::MetalHeap() noexcept = default;
MetalHeap::MetalHeap(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
MetalHeap::~MetalHeap() = default;
MetalHeap::MetalHeap(MetalHeap&&) noexcept = default;
MetalHeap& MetalHeap::operator=(MetalHeap&&) noexcept = default;

bool MetalHeap::valid() const noexcept {
    return impl_ && impl_->heap != nil;
}

size_t MetalHeap::size() const noexcept {
    return valid() ? static_cast<size_t>(impl_->heap.size) : 0;
}

size_t MetalHeap::used_size() const noexcept {
    return valid() ? static_cast<size_t>(impl_->heap.usedSize) : 0;
}

size_t MetalHeap::max_available_size(size_t alignment) const noexcept {
    if (!valid()) return 0;
    return static_cast<size_t>([impl_->heap maxAvailableSizeWithAlignment:alignment]);
}

BufferStorageMode MetalHeap::storage_mode() const noexcept {
    return valid() ? impl_->storage_mode : BufferStorageMode::Private;
}

bool MetalHeap::is_placement() const noexcept {
    return valid() ? impl_->placement : false;
}

bool MetalHeap::is_untracked() const noexcept {
    return valid() ? impl_->untracked : false;
}

std::string MetalHeap::label() const {
    if (!valid()) return {};
    @autoreleasepool {
        return from_nsstring(impl_->heap.label);
    }
}

Result<MetalBuffer> MetalHeap::alloc_buffer(size_t bytes, std::string_view label) {
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "MetalHeap is not valid");
    }
    if (impl_->placement) {
        return make_error(ErrorCode::InvalidArgument,
                          "Cannot call automatic alloc_buffer() on a placement MetalHeap; use alloc_buffer_at()");
    }
    if (bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "Buffer allocation size must be > 0");
    }
    @autoreleasepool {
        MTLResourceOptions opts = to_mtl_resource_options(impl_->storage_mode, impl_->untracked);
        id<MTLBuffer> buf = [impl_->heap newBufferWithLength:bytes options:opts];
        if (!buf) {
            return make_error(ErrorCode::OutOfMemory, "MTLHeap newBufferWithLength failed");
        }
        if (!label.empty()) {
            buf.label = to_nsstring(label);
        }
        auto bimpl = std::make_unique<MetalBuffer::Impl>();
        bimpl->buffer = buf;
        bimpl->logical_length = bytes;
        bimpl->storage_mode = impl_->storage_mode;
        bimpl->untracked = impl_->untracked;
        return MetalBuffer(std::move(bimpl));
    }
}

Result<MetalBuffer> MetalHeap::alloc_buffer_at(size_t bytes, size_t offset, std::string_view label) {
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "MetalHeap is not valid");
    }
    if (!impl_->placement) {
        return make_error(ErrorCode::InvalidArgument,
                          "alloc_buffer_at() requires a placement MetalHeap");
    }
    if (bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "Buffer allocation size must be > 0");
    }
    @autoreleasepool {
        MTLResourceOptions opts = to_mtl_resource_options(impl_->storage_mode, impl_->untracked);
        id<MTLBuffer> buf = [impl_->heap newBufferWithLength:bytes options:opts offset:offset];
        if (!buf) {
            return make_error(ErrorCode::OutOfMemory, "MTLHeap placement newBufferWithLength:offset: failed");
        }
        if (!label.empty()) {
            buf.label = to_nsstring(label);
        }
        auto bimpl = std::make_unique<MetalBuffer::Impl>();
        bimpl->buffer = buf;
        bimpl->logical_length = bytes;
        bimpl->storage_mode = impl_->storage_mode;
        bimpl->untracked = impl_->untracked;
        return MetalBuffer(std::move(bimpl));
    }
}

// -----------------------------------------------------------------------------
// ResidencySet
// -----------------------------------------------------------------------------
ResidencySet::ResidencySet() noexcept = default;
ResidencySet::ResidencySet(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ResidencySet::~ResidencySet() = default;
ResidencySet::ResidencySet(ResidencySet&&) noexcept = default;
ResidencySet& ResidencySet::operator=(ResidencySet&&) noexcept = default;

bool ResidencySet::valid() const noexcept {
    return impl_ && impl_->set != nil;
}

void ResidencySet::add_buffer(const MetalBuffer& buffer) {
    if (valid() && buffer.valid()) {
        [impl_->set addAllocation:buffer.impl()->buffer];
    }
}

void ResidencySet::add_heap(const MetalHeap& heap) {
    if (valid() && heap.valid()) {
        [impl_->set addAllocation:heap.impl()->heap];
    }
}

void ResidencySet::remove_buffer(const MetalBuffer& buffer) {
    if (valid() && buffer.valid()) {
        [impl_->set removeAllocation:buffer.impl()->buffer];
    }
}

void ResidencySet::remove_heap(const MetalHeap& heap) {
    if (valid() && heap.valid()) {
        [impl_->set removeAllocation:heap.impl()->heap];
    }
}

void ResidencySet::remove_all() {
    if (valid()) {
        [impl_->set removeAllAllocations];
    }
}

void ResidencySet::commit() {
    if (valid()) {
        [impl_->set commit];
    }
}

void ResidencySet::request_residency() {
    if (valid()) {
        [impl_->set requestResidency];
    }
}

void ResidencySet::end_residency() {
    if (valid()) {
        [impl_->set endResidency];
    }
}

size_t ResidencySet::allocation_count() const noexcept {
    return valid() ? static_cast<size_t>(impl_->set.allocationCount) : 0;
}

uint64_t ResidencySet::allocated_size() const noexcept {
    return valid() ? static_cast<uint64_t>(impl_->set.allocatedSize) : 0;
}

std::string ResidencySet::label() const {
    if (!valid()) return {};
    @autoreleasepool {
        return from_nsstring(impl_->set.label);
    }
}

// -----------------------------------------------------------------------------
// SharedEvent
// -----------------------------------------------------------------------------
SharedEvent::SharedEvent() noexcept = default;
SharedEvent::SharedEvent(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
SharedEvent::~SharedEvent() = default;
SharedEvent::SharedEvent(SharedEvent&&) noexcept = default;
SharedEvent& SharedEvent::operator=(SharedEvent&&) noexcept = default;

bool SharedEvent::valid() const noexcept {
    return impl_ && impl_->event != nil;
}

uint64_t SharedEvent::signaled_value() const noexcept {
    return valid() ? impl_->event.signaledValue : 0;
}

void SharedEvent::set_signaled_value(uint64_t value) noexcept {
    if (valid()) {
        impl_->event.signaledValue = value;
    }
}

bool SharedEvent::wait_until_signaled(uint64_t value, uint64_t timeout_ms) const noexcept {
    if (!valid()) return false;
    return [impl_->event waitUntilSignaledValue:value timeoutMS:timeout_ms] ? true : false;
}

void SharedEvent::notify_at_value(uint64_t value, std::function<void(uint64_t)> callback) const {
    if (!valid() || !callback) return;
    @autoreleasepool {
        auto cb_ptr = std::make_shared<std::function<void(uint64_t)>>(std::move(callback));
        [impl_->event notifyListener:[MTLSharedEventListener sharedListener]
                             atValue:value
                               block:^(id<MTLSharedEvent> /*ev*/, uint64_t signaled) {
                                   (*cb_ptr)(signaled);
                               }];
    }
}

// -----------------------------------------------------------------------------
// CounterHeap (MTL4CounterHeap)
// -----------------------------------------------------------------------------
CounterHeap::CounterHeap() noexcept = default;
CounterHeap::CounterHeap(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
CounterHeap::~CounterHeap() = default;
CounterHeap::CounterHeap(CounterHeap&&) noexcept = default;
CounterHeap& CounterHeap::operator=(CounterHeap&&) noexcept = default;

bool CounterHeap::valid() const noexcept {
    return impl_ && impl_->heap != nil;
}

size_t CounterHeap::count() const noexcept {
    return valid() ? static_cast<size_t>(impl_->heap.count) : 0;
}

uint64_t CounterHeap::timestamp_frequency_hz() const noexcept {
    return valid() ? impl_->timestamp_freq_hz : 0;
}

void CounterHeap::invalidate(size_t start, size_t count) {
    if (!valid() || count == 0) return;
    const size_t heap_count = static_cast<size_t>(impl_->heap.count);
    if (start > heap_count || count > heap_count - start) return;
    [impl_->heap invalidateCounterRange:NSMakeRange(start, count)];
}

Result<std::vector<uint64_t>> CounterHeap::resolve_timestamps_ticks(size_t start, size_t count) const {
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "CounterHeap is not valid");
    }
    if (count == 0) {
        return std::vector<uint64_t>{};
    }
    const size_t heap_count = static_cast<size_t>(impl_->heap.count);
    if (start > heap_count || count > heap_count - start) {
        return make_error(ErrorCode::InvalidArgument, "CounterHeap resolve range out of bounds");
    }
    @autoreleasepool {
        NSData* data = [impl_->heap resolveCounterRange:NSMakeRange(start, count)];
        if (!data || data.length < count * sizeof(MTL4TimestampHeapEntry)) {
            return make_error(ErrorCode::RuntimeError, "MTL4CounterHeap resolveCounterRange returned invalid data");
        }
        const auto* entries = static_cast<const MTL4TimestampHeapEntry*>(data.bytes);
        std::vector<uint64_t> out(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = entries[i].timestamp;
        }
        return out;
    }
}

Result<std::vector<uint64_t>> CounterHeap::resolve_timestamps_ns(size_t start, size_t count) const {
    auto ticks = resolve_timestamps_ticks(start, count);
    if (!ticks) return std::unexpected(ticks.error());
    const uint64_t freq = impl_->timestamp_freq_hz;
    if (freq == 0) {
        return make_error(ErrorCode::RuntimeError, "GPU timestamp frequency is 0");
    }
    std::vector<uint64_t> ns(ticks->size());
    for (size_t i = 0; i < ticks->size(); ++i) {
        const __uint128_t num = static_cast<__uint128_t>((*ticks)[i]) * 1000000000ull;
        ns[i] = static_cast<uint64_t>(num / freq);
    }
    return ns;
}

Result<double> CounterHeap::resolve_delta_ms(size_t start_index, size_t end_index) const {
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "CounterHeap is not valid");
    }
    const size_t heap_count = static_cast<size_t>(impl_->heap.count);
    if (start_index >= heap_count || end_index >= heap_count || end_index < start_index) {
        return make_error(ErrorCode::InvalidArgument, "CounterHeap delta index out of bounds");
    }
    const size_t span_len = (end_index - start_index) + 1;
    auto ticks = resolve_timestamps_ticks(start_index, span_len);
    if (!ticks) return std::unexpected(ticks.error());
    if (ticks->empty()) {
        return make_error(ErrorCode::RuntimeError, "CounterHeap returned empty timestamp span");
    }
    const uint64_t freq = impl_->timestamp_freq_hz;
    if (freq == 0) {
        return make_error(ErrorCode::RuntimeError, "GPU timestamp frequency is 0");
    }
    const uint64_t t0 = ticks->front();
    const uint64_t t1 = ticks->back();
    if (t1 < t0) {
        return 0.0;
    }
    return static_cast<double>(t1 - t0) * 1e3 / static_cast<double>(freq);
}

// -----------------------------------------------------------------------------
// Metal4Device
// -----------------------------------------------------------------------------
Metal4Device::Metal4Device() noexcept = default;
Metal4Device::Metal4Device(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Metal4Device::~Metal4Device() = default;
Metal4Device::Metal4Device(Metal4Device&&) noexcept = default;
Metal4Device& Metal4Device::operator=(Metal4Device&&) noexcept = default;

Result<Metal4Device> Metal4Device::create_default() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return make_error(ErrorCode::DeviceUnavailable,
                              "MTLCreateSystemDefaultDevice() returned nil (no GPU access or sandboxed)");
        }
        if (![dev supportsFamily:MTLGPUFamilyMetal4]) {
            return make_error(ErrorCode::Unsupported,
                              "Metal device does not support MTLGPUFamilyMetal4");
        }

        auto impl = std::make_unique<Impl>();
        impl->device = dev;

        DeviceInfo& info = impl->info;
        info.host = query_host_hardware_info();
        info.name = from_nsstring(dev.name);
        info.architecture_name = from_nsstring(dev.architecture.name);
        info.registry_id = static_cast<uint64_t>(dev.registryID);
        info.recommended_max_working_set_bytes = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
        info.max_buffer_length = static_cast<uint64_t>(dev.maxBufferLength);
        info.max_threadgroup_memory_bytes = static_cast<uint64_t>(dev.maxThreadgroupMemoryLength);
        MTLSize max_tg = dev.maxThreadsPerThreadgroup;
        info.max_threads_per_threadgroup = {
            static_cast<uint32_t>(max_tg.width),
            static_cast<uint32_t>(max_tg.height),
            static_cast<uint32_t>(max_tg.depth)
        };
        info.timestamp_frequency_hz = [dev queryTimestampFrequency];
        info.timestamp_entry_size_bytes = static_cast<uint64_t>([dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp]);
        info.has_unified_memory = dev.hasUnifiedMemory ? true : false;
        info.supports_apple10 = [dev supportsFamily:MTLGPUFamilyApple10] ? true : false;
        info.supports_apple11 = [dev supportsFamily:MTLGPUFamilyApple11] ? true : false;
        info.supports_metal3 = [dev supportsFamily:MTLGPUFamilyMetal3] ? true : false;
        info.supports_metal4 = [dev supportsFamily:MTLGPUFamilyMetal4] ? true : false;
        info.supports_dynamic_libraries = dev.supportsDynamicLibraries ? true : false;
        info.supports_function_pointers = dev.supportsFunctionPointers ? true : false;

        return Metal4Device(std::move(impl));
    }
}

bool Metal4Device::valid() const noexcept {
    return impl_ && impl_->device != nil;
}

const DeviceInfo& Metal4Device::info() const noexcept {
    static const DeviceInfo kEmpty{};
    return valid() ? impl_->info : kEmpty;
}

ThermalState Metal4Device::query_thermal_state() const noexcept {
    return query_system_thermal_state();
}

uint64_t Metal4Device::current_allocated_size() const noexcept {
    return valid() ? static_cast<uint64_t>(impl_->device.currentAllocatedSize) : 0;
}

Result<MetalBuffer> Metal4Device::alloc_buffer(
    size_t bytes,
    BufferStorageMode mode,
    bool untracked,
    std::string_view label)
{
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    if (bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "Buffer allocation size must be > 0");
    }
    if (bytes > impl_->info.max_buffer_length) {
        return make_error(ErrorCode::OutOfMemory, "Requested buffer exceeds device maxBufferLength");
    }
    @autoreleasepool {
        MTLResourceOptions opts = to_mtl_resource_options(mode, untracked);
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:bytes options:opts];
        if (!buf) {
            return make_error(ErrorCode::OutOfMemory, "newBufferWithLength failed");
        }
        if (!label.empty()) {
            buf.label = to_nsstring(label);
        }
        auto bimpl = std::make_unique<MetalBuffer::Impl>();
        bimpl->buffer = buf;
        bimpl->logical_length = bytes;
        bimpl->storage_mode = mode;
        bimpl->untracked = untracked;
        return MetalBuffer(std::move(bimpl));
    }
}

Result<MetalBuffer> Metal4Device::map_file_readonly(
    const std::filesystem::path& path,
    size_t offset,
    size_t length,
    bool mlock_pages,
    std::string_view label)
{
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    if (!is_aligned(offset, kPageSize)) {
        return make_error(ErrorCode::AlignmentError,
                          "map_file_readonly offset must be 16 KiB-aligned");
    }

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return make_error(ErrorCode::IoError,
                          "open() failed for " + path.string() + ": " + std::strerror(errno));
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        int saved = errno;
        ::close(fd);
        return make_error(ErrorCode::IoError,
                          "fstat() failed for " + path.string() + ": " + std::strerror(saved));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return make_error(ErrorCode::InvalidArgument,
                          "map_file_readonly requires a regular file with non-negative size");
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (offset > file_size) {
        ::close(fd);
        return make_error(ErrorCode::InvalidArgument, "map_file_readonly offset exceeds file size");
    }

    const size_t remaining = file_size - offset;
    const size_t logical_len = (length == 0) ? remaining : length;
    if (logical_len == 0 || logical_len > remaining) {
        ::close(fd);
        return make_error(ErrorCode::InvalidArgument, "map_file_readonly range is empty or exceeds EOF");
    }

    const size_t mapped_len = align_up(logical_len, kPageSize);
    if (mapped_len > impl_->info.max_buffer_length) {
        ::close(fd);
        return make_error(ErrorCode::OutOfMemory, "Mapped file region exceeds device maxBufferLength");
    }

    void* ptr = ::mmap(nullptr, mapped_len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(offset));
    int mmap_errno = errno;
    ::close(fd);
    if (ptr == MAP_FAILED) {
        return make_error(ErrorCode::IoError,
                          "mmap() failed for " + path.string() + ": " + std::strerror(mmap_errno));
    }

    bool did_mlock = false;
    if (mlock_pages) {
        if (::mlock(ptr, mapped_len) != 0) {
            int saved = errno;
            ::munmap(ptr, mapped_len);
            return make_error(ErrorCode::OutOfMemory,
                              "mlock() failed for " + path.string() + ": " + std::strerror(saved));
        }
        did_mlock = true;
    }

    @autoreleasepool {
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:ptr
                                                             length:mapped_len
                                                            options:opts
                                                        deallocator:^(void* p, NSUInteger len) {
                                                            if (did_mlock) {
                                                                ::munlock(p, len);
                                                            }
                                                            ::munmap(p, len);
                                                        }];
        if (!buf) {
            if (did_mlock) {
                ::munlock(ptr, mapped_len);
            }
            ::munmap(ptr, mapped_len);
            return make_error(ErrorCode::RuntimeError,
                              "newBufferWithBytesNoCopy failed for mmap region");
        }
        if (!label.empty()) {
            buf.label = to_nsstring(label);
        } else {
            buf.label = to_nsstring(path.filename().string());
        }
        auto bimpl = std::make_unique<MetalBuffer::Impl>();
        bimpl->buffer = buf;
        bimpl->logical_length = logical_len;
        bimpl->storage_mode = BufferStorageMode::Shared;
        bimpl->untracked = true;
        bimpl->mlocked = did_mlock;
        return MetalBuffer(std::move(bimpl));
    }
}

Result<MetalBuffer> Metal4Device::wrap_external_memory_nocopy(
    void* aligned_ptr,
    size_t aligned_bytes,
    std::function<void(void*, size_t)> deallocator,
    bool untracked,
    std::string_view label)
{
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    if (!aligned_ptr || aligned_bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "aligned_ptr and aligned_bytes must be non-zero");
    }
    if (!is_aligned(reinterpret_cast<uintptr_t>(aligned_ptr), kPageSize) ||
        !is_aligned(aligned_bytes, kPageSize)) {
        return make_error(ErrorCode::AlignmentError,
                          "wrap_external_memory_nocopy requires 16 KiB-aligned pointer and length");
    }
    @autoreleasepool {
        MTLResourceOptions opts = to_mtl_resource_options(BufferStorageMode::Shared, untracked);
        void (^dealloc_block)(void*, NSUInteger) = nil;
        if (deallocator) {
            auto fn_ptr = std::make_shared<std::function<void(void*, size_t)>>(std::move(deallocator));
            dealloc_block = ^(void* p, NSUInteger len) {
                (*fn_ptr)(p, static_cast<size_t>(len));
            };
        }
        id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:aligned_ptr
                                                             length:aligned_bytes
                                                            options:opts
                                                        deallocator:dealloc_block];
        if (!buf) {
            return make_error(ErrorCode::RuntimeError, "newBufferWithBytesNoCopy failed");
        }
        if (!label.empty()) {
            buf.label = to_nsstring(label);
        }
        auto bimpl = std::make_unique<MetalBuffer::Impl>();
        bimpl->buffer = buf;
        bimpl->logical_length = aligned_bytes;
        bimpl->storage_mode = BufferStorageMode::Shared;
        bimpl->untracked = untracked;
        return MetalBuffer(std::move(bimpl));
    }
}

Result<MetalHeap> Metal4Device::create_heap(
    size_t bytes,
    BufferStorageMode mode,
    bool untracked,
    bool placement,
    std::string_view label)
{
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    if (bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "Heap size must be > 0");
    }
    @autoreleasepool {
        MTLHeapDescriptor* desc = [MTLHeapDescriptor new];
        desc.size = bytes;
        desc.storageMode = to_mtl_storage_mode(mode);
        desc.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        desc.hazardTrackingMode = untracked ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
        desc.type = placement ? MTLHeapTypePlacement : MTLHeapTypeAutomatic;

        id<MTLHeap> heap = [impl_->device newHeapWithDescriptor:desc];
        if (!heap) {
            return make_error(ErrorCode::OutOfMemory, "newHeapWithDescriptor failed");
        }
        if (!label.empty()) {
            heap.label = to_nsstring(label);
        }
        auto himpl = std::make_unique<MetalHeap::Impl>();
        himpl->heap = heap;
        himpl->storage_mode = mode;
        himpl->placement = placement;
        himpl->untracked = untracked;
        return MetalHeap(std::move(himpl));
    }
}

Result<ResidencySet> Metal4Device::create_residency_set(
    size_t initial_capacity,
    std::string_view label)
{
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = initial_capacity;
        if (!label.empty()) {
            desc.label = to_nsstring(label);
        }
        NSError* err = nil;
        id<MTLResidencySet> set = [impl_->device newResidencySetWithDescriptor:desc error:&err];
        if (!set) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "newResidencySetWithDescriptor failed"));
        }
        auto rimpl = std::make_unique<ResidencySet::Impl>();
        rimpl->set = set;
        return ResidencySet(std::move(rimpl));
    }
}

Result<SharedEvent> Metal4Device::create_shared_event(std::string_view label) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        id<MTLSharedEvent> ev = [impl_->device newSharedEvent];
        if (!ev) {
            return make_error(ErrorCode::RuntimeError, "newSharedEvent failed");
        }
        if (!label.empty()) {
            ev.label = to_nsstring(label);
        }
        auto eimpl = std::make_unique<SharedEvent::Impl>();
        eimpl->event = ev;
        return SharedEvent(std::move(eimpl));
    }
}

Result<CounterHeap> Metal4Device::create_timestamp_heap(size_t count, std::string_view label) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    if (count == 0) {
        return make_error(ErrorCode::InvalidArgument, "CounterHeap count must be > 0");
    }
    @autoreleasepool {
        MTL4CounterHeapDescriptor* desc = [MTL4CounterHeapDescriptor new];
        desc.type = MTL4CounterHeapTypeTimestamp;
        desc.count = count;

        NSError* err = nil;
        id<MTL4CounterHeap> heap = [impl_->device newCounterHeapWithDescriptor:desc error:&err];
        if (!heap) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "newCounterHeapWithDescriptor failed"));
        }
        if (!label.empty()) {
            heap.label = to_nsstring(label);
        }
        auto cimpl = std::make_unique<CounterHeap::Impl>();
        cimpl->heap = heap;
        cimpl->timestamp_freq_hz = impl_->info.timestamp_frequency_hz;
        return CounterHeap(std::move(cimpl));
    }
}

} // namespace octoling
