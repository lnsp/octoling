#include "hal_internal.h"

namespace octoling {

// -----------------------------------------------------------------------------
// IOFileHandle (MTLIOFileHandle)
// -----------------------------------------------------------------------------
IOFileHandle::IOFileHandle() noexcept = default;
IOFileHandle::IOFileHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
IOFileHandle::~IOFileHandle() = default;
IOFileHandle::IOFileHandle(IOFileHandle&&) noexcept = default;
IOFileHandle& IOFileHandle::operator=(IOFileHandle&&) noexcept = default;

bool IOFileHandle::valid() const noexcept {
    return impl_ && impl_->handle != nil;
}

// -----------------------------------------------------------------------------
// IOCommandBuffer (MTLIOCommandBuffer)
// -----------------------------------------------------------------------------
IOCommandBuffer::IOCommandBuffer() noexcept = default;
IOCommandBuffer::IOCommandBuffer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
IOCommandBuffer::~IOCommandBuffer() = default;
IOCommandBuffer::IOCommandBuffer(IOCommandBuffer&&) noexcept = default;
IOCommandBuffer& IOCommandBuffer::operator=(IOCommandBuffer&&) noexcept = default;

bool IOCommandBuffer::valid() const noexcept {
    return impl_ && impl_->buffer != nil;
}

void IOCommandBuffer::load_buffer(
    const IOFileHandle& file,
    size_t file_offset,
    const MetalBuffer& dst,
    size_t dst_offset,
    size_t bytes)
{
    if (!valid()) return;
    if (!file.valid() || !dst.valid() || bytes == 0 ||
        dst_offset > dst.length() || bytes > dst.length() - dst_offset) {
        impl_->has_validation_error = true;
        impl_->validation_error = "Invalid MTLIO load_buffer arguments (invalid handle/buffer, zero bytes, or out-of-bounds range)";
        return;
    }
    [impl_->buffer loadBuffer:dst.impl()->buffer
                       offset:dst_offset
                         size:bytes
                 sourceHandle:file.impl()->handle
           sourceHandleOffset:file_offset];
}

void IOCommandBuffer::add_barrier() {
    if (valid()) {
        [impl_->buffer addBarrier];
    }
}

void IOCommandBuffer::wait_for_event(const SharedEvent& event, uint64_t value) {
    if (valid() && event.valid()) {
        [impl_->buffer waitForEvent:event.impl()->event value:value];
    }
}

void IOCommandBuffer::signal_event(const SharedEvent& event, uint64_t value) {
    if (valid() && event.valid()) {
        [impl_->buffer signalEvent:event.impl()->event value:value];
    }
}

void IOCommandBuffer::commit() {
    if (valid()) {
        [impl_->buffer commit];
    }
}

void IOCommandBuffer::wait_until_completed() {
    if (valid()) {
        [impl_->buffer waitUntilCompleted];
    }
}

IOStatus IOCommandBuffer::status() const noexcept {
    if (!valid() || impl_->has_validation_error) return IOStatus::Error;
    switch (impl_->buffer.status) {
        case MTLIOStatusPending:   return IOStatus::Pending;
        case MTLIOStatusCancelled: return IOStatus::Cancelled;
        case MTLIOStatusError:     return IOStatus::Error;
        case MTLIOStatusComplete:  return IOStatus::Complete;
    }
    return IOStatus::Error;
}

std::string IOCommandBuffer::error_message() const {
    if (!valid()) return "IOCommandBuffer is invalid";
    if (impl_->has_validation_error) return impl_->validation_error;
    @autoreleasepool {
        return impl_->buffer.error ? format_nserror(impl_->buffer.error, "MTLIO error") : std::string{};
    }
}

// -----------------------------------------------------------------------------
// MetalIOQueue (MTLIOCommandQueue)
// -----------------------------------------------------------------------------
MetalIOQueue::MetalIOQueue() noexcept = default;
MetalIOQueue::MetalIOQueue(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
MetalIOQueue::~MetalIOQueue() = default;
MetalIOQueue::MetalIOQueue(MetalIOQueue&&) noexcept = default;
MetalIOQueue& MetalIOQueue::operator=(MetalIOQueue&&) noexcept = default;

bool MetalIOQueue::valid() const noexcept {
    return impl_ && impl_->queue != nil;
}

Result<IOCommandBuffer> MetalIOQueue::begin_batch() {
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "MetalIOQueue is not valid");
    }
    @autoreleasepool {
        id<MTLIOCommandBuffer> cb = [impl_->queue commandBuffer];
        if (!cb) {
            return make_error(ErrorCode::RuntimeError, "MTLIOCommandQueue commandBuffer returned nil");
        }
        auto bimpl = std::make_unique<IOCommandBuffer::Impl>();
        bimpl->buffer = cb;
        return IOCommandBuffer(std::move(bimpl));
    }
}

void MetalIOQueue::enqueue_barrier() {
    if (valid()) {
        [impl_->queue enqueueBarrier];
    }
}

Status MetalIOQueue::load_buffer_sync(
    const IOFileHandle& file,
    size_t file_offset,
    const MetalBuffer& dst,
    size_t dst_offset,
    size_t bytes)
{
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "MetalIOQueue is not valid");
    }
    if (!file.valid()) {
        return make_error(ErrorCode::InvalidArgument, "MTLIO load_buffer_sync: IOFileHandle is invalid");
    }
    if (!dst.valid()) {
        return make_error(ErrorCode::InvalidArgument, "MTLIO load_buffer_sync: destination MetalBuffer is invalid");
    }
    if (bytes == 0 || dst_offset > dst.length() || bytes > dst.length() - dst_offset) {
        return make_error(ErrorCode::InvalidArgument,
                          "MTLIO load_buffer_sync: invalid byte count or destination range out of bounds");
    }
    auto batch = begin_batch();
    if (!batch) return std::unexpected(batch.error());
    batch->load_buffer(file, file_offset, dst, dst_offset, bytes);
    batch->commit();
    batch->wait_until_completed();
    if (batch->status() != IOStatus::Complete) {
        return make_error(ErrorCode::IoError,
                          "MTLIO load_buffer_sync failed: " + batch->error_message());
    }
    return {};
}

// -----------------------------------------------------------------------------
// Metal4Device Factory Methods for GPU-Direct NVMe I/O
// -----------------------------------------------------------------------------
Result<MetalIOQueue> Metal4Device::create_io_queue(const IOQueueConfig& cfg) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        MTLIOCommandQueueDescriptor* desc = [MTLIOCommandQueueDescriptor new];
        desc.type = cfg.concurrent ? MTLIOCommandQueueTypeConcurrent : MTLIOCommandQueueTypeSerial;
        switch (cfg.priority) {
            case IOPriority::High:   desc.priority = MTLIOPriorityHigh; break;
            case IOPriority::Normal: desc.priority = MTLIOPriorityNormal; break;
            case IOPriority::Low:    desc.priority = MTLIOPriorityLow; break;
        }
        if (cfg.max_command_buffer_count > 0) {
            desc.maxCommandBufferCount = cfg.max_command_buffer_count;
        }
        if (cfg.max_commands_in_flight > 0) {
            desc.maxCommandsInFlight = cfg.max_commands_in_flight;
        }
        NSError* err = nil;
        id<MTLIOCommandQueue> q = [impl_->device newIOCommandQueueWithDescriptor:desc error:&err];
        if (!q) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "newIOCommandQueueWithDescriptor failed"));
        }
        if (!cfg.label.empty()) {
            q.label = to_nsstring(cfg.label);
        }
        auto qimpl = std::make_unique<MetalIOQueue::Impl>();
        qimpl->queue = q;
        return MetalIOQueue(std::move(qimpl));
    }
}

Result<IOFileHandle> Metal4Device::open_io_file(const std::filesystem::path& path) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:to_nsstring(path.string())];
        NSError* err = nil;
        id<MTLIOFileHandle> fh = [impl_->device newIOFileHandleWithURL:url error:&err];
        if (!fh) {
            return make_error(ErrorCode::IoError,
                              "newIOFileHandleWithURL failed for " + path.string() + ": " +
                                  format_nserror(err, "unknown"));
        }
        fh.label = to_nsstring(path.filename().string());
        auto himpl = std::make_unique<IOFileHandle::Impl>();
        himpl->handle = fh;
        return IOFileHandle(std::move(himpl));
    }
}

} // namespace octoling
