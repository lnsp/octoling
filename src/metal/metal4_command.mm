#include "hal_internal.h"

#include <cassert>

namespace octoling {

// -----------------------------------------------------------------------------
// ArgumentTable (MTL4ArgumentTable)
// -----------------------------------------------------------------------------
ArgumentTable::ArgumentTable() noexcept = default;
ArgumentTable::ArgumentTable(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ArgumentTable::~ArgumentTable() = default;
ArgumentTable::ArgumentTable(ArgumentTable&&) noexcept = default;
ArgumentTable& ArgumentTable::operator=(ArgumentTable&&) noexcept = default;

bool ArgumentTable::valid() const noexcept {
    return impl_ && impl_->table != nil;
}

uint32_t ArgumentTable::max_buffer_bind_count() const noexcept {
    return valid() ? impl_->max_buffers : 0;
}

void ArgumentTable::set_address(GPUAddress gpu_address, uint32_t binding_index) {
    if (!valid()) return;
    assert(binding_index < impl_->max_buffers);
    [impl_->table setAddress:static_cast<MTLGPUAddress>(gpu_address) atIndex:binding_index];
}

void ArgumentTable::set_buffer(const MetalBuffer& buffer, size_t byte_offset, uint32_t binding_index) {
    if (!valid() || !buffer.valid()) return;
    assert(binding_index < impl_->max_buffers);
    const MTLGPUAddress addr = buffer.impl()->buffer.gpuAddress + static_cast<MTLGPUAddress>(byte_offset);
    [impl_->table setAddress:addr atIndex:binding_index];
}

void ArgumentTable::set_resource(uint64_t resource_id, uint32_t binding_index) {
    if (!valid()) return;
    assert(binding_index < impl_->max_buffers);
    MTLResourceID rid;
    rid._impl = resource_id;
    [impl_->table setResource:rid atBufferIndex:binding_index];
}

// -----------------------------------------------------------------------------
// CommandAllocator (MTL4CommandAllocator)
// -----------------------------------------------------------------------------
CommandAllocator::CommandAllocator() noexcept = default;
CommandAllocator::CommandAllocator(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
CommandAllocator::~CommandAllocator() = default;
CommandAllocator::CommandAllocator(CommandAllocator&&) noexcept = default;
CommandAllocator& CommandAllocator::operator=(CommandAllocator&&) noexcept = default;

bool CommandAllocator::valid() const noexcept {
    return impl_ && impl_->allocator != nil;
}

void CommandAllocator::reset() {
    if (valid()) {
        [impl_->allocator reset];
    }
}

uint64_t CommandAllocator::allocated_size() const noexcept {
    return valid() ? [impl_->allocator allocatedSize] : 0;
}

// -----------------------------------------------------------------------------
// ComputeCommandEncoder (MTL4ComputeCommandEncoder)
// -----------------------------------------------------------------------------
ComputeCommandEncoder::ComputeCommandEncoder() noexcept = default;
ComputeCommandEncoder::ComputeCommandEncoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

ComputeCommandEncoder::~ComputeCommandEncoder() {
    end_encoding();
}

ComputeCommandEncoder::ComputeCommandEncoder(ComputeCommandEncoder&&) noexcept = default;
ComputeCommandEncoder& ComputeCommandEncoder::operator=(ComputeCommandEncoder&&) noexcept = default;

bool ComputeCommandEncoder::valid() const noexcept {
    return impl_ && impl_->encoder != nil && !impl_->ended;
}

void ComputeCommandEncoder::set_argument_table(const ArgumentTable& table) {
    if (valid() && table.valid()) {
        [impl_->encoder setArgumentTable:table.impl()->table];
    }
}

void ComputeCommandEncoder::set_pipeline(const ComputePipeline& pipeline) {
    if (valid() && pipeline.valid()) {
        [impl_->encoder setComputePipelineState:pipeline.impl()->pso];
    }
}

void ComputeCommandEncoder::set_threadgroup_memory_length(size_t bytes, uint32_t index) {
    if (valid()) {
        [impl_->encoder setThreadgroupMemoryLength:bytes atIndex:index];
    }
}

void ComputeCommandEncoder::dispatch_threadgroups(Size3D threadgroups_per_grid, Size3D threads_per_threadgroup) {
    if (valid()) {
        [impl_->encoder dispatchThreadgroups:to_mtl_size(threadgroups_per_grid)
                       threadsPerThreadgroup:to_mtl_size(threads_per_threadgroup)];
    }
}

void ComputeCommandEncoder::dispatch_threads(Size3D threads_per_grid, Size3D threads_per_threadgroup) {
    if (valid()) {
        [impl_->encoder dispatchThreads:to_mtl_size(threads_per_grid)
                  threadsPerThreadgroup:to_mtl_size(threads_per_threadgroup)];
    }
}

void ComputeCommandEncoder::dispatch_threadgroups_indirect(
    GPUAddress indirect_buffer_addr,
    Size3D threads_per_threadgroup)
{
    if (!valid()) return;
    assert((indirect_buffer_addr & 3ull) == 0 && "MTL4 indirect buffer address must be 4-byte aligned");
    [impl_->encoder dispatchThreadgroupsWithIndirectBuffer:static_cast<MTLGPUAddress>(indirect_buffer_addr)
                                     threadsPerThreadgroup:to_mtl_size(threads_per_threadgroup)];
}

void ComputeCommandEncoder::barrier(VisibilityOptions visibility) {
    if (valid()) {
        [impl_->encoder barrierAfterEncoderStages:MTLStageDispatch
                              beforeEncoderStages:MTLStageDispatch
                                visibilityOptions:to_mtl4_visibility(visibility)];
    }
}

void ComputeCommandEncoder::barrier_stages(
    PipelineStage after_stages,
    PipelineStage before_stages,
    VisibilityOptions visibility)
{
    if (valid()) {
        [impl_->encoder barrierAfterEncoderStages:to_mtl_stages(after_stages)
                              beforeEncoderStages:to_mtl_stages(before_stages)
                                visibilityOptions:to_mtl4_visibility(visibility)];
    }
}

void ComputeCommandEncoder::copy_buffer(
    const MetalBuffer& src, size_t src_offset,
    const MetalBuffer& dst, size_t dst_offset,
    size_t bytes)
{
    if (valid() && src.valid() && dst.valid() && bytes > 0) {
        [impl_->encoder copyFromBuffer:src.impl()->buffer
                          sourceOffset:src_offset
                              toBuffer:dst.impl()->buffer
                     destinationOffset:dst_offset
                                  size:bytes];
    }
}

void ComputeCommandEncoder::fill_buffer(
    const MetalBuffer& dst, size_t offset, size_t bytes, uint8_t value)
{
    if (valid() && dst.valid() && bytes > 0) {
        [impl_->encoder fillBuffer:dst.impl()->buffer range:NSMakeRange(offset, bytes) value:value];
    }
}

void ComputeCommandEncoder::write_timestamp(
    const CounterHeap& heap,
    size_t index,
    TimestampGranularity granularity)
{
    if (!valid() || !heap.valid()) return;
    MTL4TimestampGranularity mtl_gran = (granularity == TimestampGranularity::Precise)
                                            ? MTL4TimestampGranularityPrecise
                                            : MTL4TimestampGranularityRelaxed;
    [impl_->encoder writeTimestampWithGranularity:mtl_gran
                                         intoHeap:heap.impl()->heap
                                          atIndex:index];
}

void ComputeCommandEncoder::push_debug_group(std::string_view label) {
    if (valid()) {
        @autoreleasepool {
            [impl_->encoder pushDebugGroup:to_nsstring(label)];
        }
    }
}

void ComputeCommandEncoder::pop_debug_group() {
    if (valid()) {
        [impl_->encoder popDebugGroup];
    }
}

void ComputeCommandEncoder::insert_debug_signpost(std::string_view label) {
    if (valid()) {
        @autoreleasepool {
            [impl_->encoder insertDebugSignpost:to_nsstring(label)];
        }
    }
}

void ComputeCommandEncoder::end_encoding() {
    if (impl_ && impl_->encoder != nil && !impl_->ended) {
        [impl_->encoder endEncoding];
        impl_->ended = true;
    }
}

// -----------------------------------------------------------------------------
// CommandBuffer (MTL4CommandBuffer)
// -----------------------------------------------------------------------------
CommandBuffer::CommandBuffer() noexcept = default;
CommandBuffer::CommandBuffer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
CommandBuffer::~CommandBuffer() = default;
CommandBuffer::CommandBuffer(CommandBuffer&&) noexcept = default;
CommandBuffer& CommandBuffer::operator=(CommandBuffer&&) noexcept = default;

bool CommandBuffer::valid() const noexcept {
    return impl_ && impl_->buffer != nil;
}

void CommandBuffer::begin(CommandAllocator& allocator) {
    if (valid() && allocator.valid()) {
        [impl_->buffer beginCommandBufferWithAllocator:allocator.impl()->allocator];
    }
}

void CommandBuffer::end() {
    if (valid()) {
        [impl_->buffer endCommandBuffer];
    }
}

void CommandBuffer::use_residency_set(const ResidencySet& residency_set) {
    if (valid() && residency_set.valid()) {
        [impl_->buffer useResidencySet:residency_set.impl()->set];
    }
}

Result<ComputeCommandEncoder> CommandBuffer::compute_encoder() {
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "CommandBuffer is not valid");
    }
    id<MTL4ComputeCommandEncoder> enc = [impl_->buffer computeCommandEncoder];
    if (!enc) {
        return make_error(ErrorCode::RuntimeError, "MTL4CommandBuffer computeCommandEncoder returned nil");
    }
    auto eimpl = std::make_unique<ComputeCommandEncoder::Impl>();
    eimpl->encoder = enc;
    eimpl->ended = false;
    return ComputeCommandEncoder(std::move(eimpl));
}

void CommandBuffer::write_timestamp(const CounterHeap& heap, size_t index) {
    if (valid() && heap.valid()) {
        [impl_->buffer writeTimestampIntoHeap:heap.impl()->heap atIndex:index];
    }
}

void CommandBuffer::resolve_counter_heap(
    const CounterHeap& heap,
    size_t start,
    size_t count,
    GPUAddress dst_buffer_addr,
    uint64_t dst_length)
{
    if (valid() && heap.valid() && count > 0) {
        [impl_->buffer resolveCounterHeap:heap.impl()->heap
                                withRange:NSMakeRange(start, count)
                               intoBuffer:MTL4BufferRangeMake(dst_buffer_addr, dst_length)
                                waitFence:nil
                              updateFence:nil];
    }
}

void CommandBuffer::push_debug_group(std::string_view label) {
    if (valid()) {
        @autoreleasepool {
            [impl_->buffer pushDebugGroup:to_nsstring(label)];
        }
    }
}

void CommandBuffer::pop_debug_group() {
    if (valid()) {
        [impl_->buffer popDebugGroup];
    }
}

// -----------------------------------------------------------------------------
// CommandQueue (MTL4CommandQueue)
// -----------------------------------------------------------------------------
CommandQueue::CommandQueue() noexcept = default;
CommandQueue::CommandQueue(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
CommandQueue::~CommandQueue() = default;
CommandQueue::CommandQueue(CommandQueue&&) noexcept = default;
CommandQueue& CommandQueue::operator=(CommandQueue&&) noexcept = default;

bool CommandQueue::valid() const noexcept {
    return impl_ && impl_->queue != nil;
}

void CommandQueue::add_residency_set(const ResidencySet& residency_set) {
    if (valid() && residency_set.valid()) {
        [impl_->queue addResidencySet:residency_set.impl()->set];
    }
}

void CommandQueue::remove_residency_set(const ResidencySet& residency_set) {
    if (valid() && residency_set.valid()) {
        [impl_->queue removeResidencySet:residency_set.impl()->set];
    }
}

void CommandQueue::commit(
    std::span<CommandBuffer* const> command_buffers,
    std::function<void(const CommitFeedback&)> feedback_cb)
{
    if (!valid() || command_buffers.empty()) return;
    @autoreleasepool {
        std::vector<id<MTL4CommandBuffer>> raw;
        raw.reserve(command_buffers.size());
        for (CommandBuffer* cb : command_buffers) {
            if (cb && cb->valid()) {
                raw.push_back(cb->impl()->buffer);
            }
        }
        if (raw.empty()) return;

        if (feedback_cb) {
            auto cb_ptr = std::make_shared<std::function<void(const CommitFeedback&)>>(std::move(feedback_cb));
            MTL4CommitOptions* opts = [MTL4CommitOptions new];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                CommitFeedback out;
                out.gpu_start_time_s = fb.GPUStartTime;
                out.gpu_end_time_s = fb.GPUEndTime;
                if (fb.error) {
                    out.error_message = format_nserror(fb.error, "GPU execution error");
                }
                (*cb_ptr)(out);
            }];
            [impl_->queue commit:raw.data() count:raw.size() options:opts];
        } else {
            [impl_->queue commit:raw.data() count:raw.size()];
        }
    }
}

void CommandQueue::commit_one(
    CommandBuffer& command_buffer,
    std::function<void(const CommitFeedback&)> feedback_cb)
{
    CommandBuffer* ptrs[1] = {&command_buffer};
    commit(std::span<CommandBuffer* const>(ptrs, 1), std::move(feedback_cb));
}

void CommandQueue::signal_event(const SharedEvent& event, uint64_t value) {
    if (valid() && event.valid()) {
        [impl_->queue signalEvent:event.impl()->event value:value];
    }
}

void CommandQueue::wait_for_event(const SharedEvent& event, uint64_t value) {
    if (valid() && event.valid()) {
        [impl_->queue waitForEvent:event.impl()->event value:value];
    }
}

// -----------------------------------------------------------------------------
// TripleBufferedCommandRing
// -----------------------------------------------------------------------------
TripleBufferedCommandRing::TripleBufferedCommandRing(
    std::vector<Slot> slots,
    SharedEvent fence_event) noexcept
    : slots_(std::move(slots)), fence_event_(std::move(fence_event)) {}

TripleBufferedCommandRing::~TripleBufferedCommandRing() {
    // MTL4CommandAllocator requires all in-flight command buffers using it to complete before teardown.
    (void)wait_all(10000);
}

TripleBufferedCommandRing& TripleBufferedCommandRing::operator=(TripleBufferedCommandRing&& other) noexcept {
    if (this != &other) {
        (void)wait_all(10000);
        slots_ = std::move(other.slots_);
        fence_event_ = std::move(other.fence_event_);
        cursor_ = other.cursor_;
        next_signal_value_ = other.next_signal_value_;
        other.cursor_ = 0;
        other.next_signal_value_ = 0;
    }
    return *this;
}

Result<TripleBufferedCommandRing::Slot*> TripleBufferedCommandRing::acquire_and_begin(uint64_t timeout_ms) {
    if (slots_.empty() || !fence_event_.valid()) {
        return make_error(ErrorCode::InvalidArgument, "TripleBufferedCommandRing is not initialized");
    }
    Slot& slot = slots_[cursor_];
    if (slot.open) {
        return make_error(ErrorCode::InvalidArgument,
                          "TripleBufferedCommandRing slot is already open and unsubmitted");
    }

    if (slot.in_flight_value > 0) {
        if (!fence_event_.wait_until_signaled(slot.in_flight_value, timeout_ms)) {
            return make_error(ErrorCode::Timeout,
                              "Timed out waiting for triple-buffered command allocator slot");
        }
    }
    slot.allocator.reset();
    slot.command_buffer.begin(slot.allocator);
    slot.open = true;
    // Advance cursor strictly AFTER wait and begin succeed so timeout retries re-acquire the same slot.
    cursor_ = (cursor_ + 1) % slots_.size();
    return &slot;
}

uint64_t TripleBufferedCommandRing::end_and_submit(
    CommandQueue& queue,
    Slot& slot,
    std::function<void(const CommitFeedback&)> feedback_cb)
{
    slot.command_buffer.end();
    slot.open = false;
    queue.commit_one(slot.command_buffer, std::move(feedback_cb));
    const uint64_t sig = ++next_signal_value_;
    queue.signal_event(fence_event_, sig);
    slot.in_flight_value = sig;
    return sig;
}

bool TripleBufferedCommandRing::wait_all(uint64_t timeout_ms) const noexcept {
    if (next_signal_value_ == 0 || !fence_event_.valid()) return true;
    return fence_event_.wait_until_signaled(next_signal_value_, timeout_ms);
}

// -----------------------------------------------------------------------------
// Metal4Device Factory Methods for Command Infrastructure
// -----------------------------------------------------------------------------
Result<CommandQueue> Metal4Device::create_command_queue(std::string_view label) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        id<MTL4CommandQueue> q = nil;
        NSError* err = nil;
        if (!label.empty()) {
            MTL4CommandQueueDescriptor* desc = [MTL4CommandQueueDescriptor new];
            desc.label = to_nsstring(label);
            q = [impl_->device newMTL4CommandQueueWithDescriptor:desc error:&err];
        } else {
            q = [impl_->device newMTL4CommandQueue];
        }
        if (!q) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "newMTL4CommandQueue failed"));
        }
        auto qimpl = std::make_unique<CommandQueue::Impl>();
        qimpl->queue = q;
        return CommandQueue(std::move(qimpl));
    }
}

Result<CommandAllocator> Metal4Device::create_command_allocator(std::string_view label) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        id<MTL4CommandAllocator> alloc = nil;
        NSError* err = nil;
        if (!label.empty()) {
            MTL4CommandAllocatorDescriptor* desc = [MTL4CommandAllocatorDescriptor new];
            desc.label = to_nsstring(label);
            alloc = [impl_->device newCommandAllocatorWithDescriptor:desc error:&err];
        } else {
            alloc = [impl_->device newCommandAllocator];
        }
        if (!alloc) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "newCommandAllocator failed"));
        }
        auto aimpl = std::make_unique<CommandAllocator::Impl>();
        aimpl->allocator = alloc;
        return CommandAllocator(std::move(aimpl));
    }
}

Result<CommandBuffer> Metal4Device::create_command_buffer(std::string_view label) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = [impl_->device newCommandBuffer];
        if (!cb) {
            return make_error(ErrorCode::RuntimeError, "newCommandBuffer failed");
        }
        if (!label.empty()) {
            cb.label = to_nsstring(label);
        }
        auto cbimpl = std::make_unique<CommandBuffer::Impl>();
        cbimpl->buffer = cb;
        return CommandBuffer(std::move(cbimpl));
    }
}

Result<ArgumentTable> Metal4Device::create_argument_table(
    uint32_t max_buffers,
    uint32_t max_textures,
    uint32_t max_samplers,
    std::string_view label)
{
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    if (max_buffers > 31 || max_textures > 128 || max_samplers > 16) {
        return make_error(ErrorCode::InvalidArgument,
                          "MTL4ArgumentTable limits exceeded (max buffers=31, textures=128, samplers=16)");
    }
    @autoreleasepool {
        MTL4ArgumentTableDescriptor* desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = max_buffers;
        desc.maxTextureBindCount = max_textures;
        desc.maxSamplerStateBindCount = max_samplers;
        desc.initializeBindings = YES;
        if (!label.empty()) {
            desc.label = to_nsstring(label);
        }
        NSError* err = nil;
        id<MTL4ArgumentTable> tbl = [impl_->device newArgumentTableWithDescriptor:desc error:&err];
        if (!tbl) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "newArgumentTableWithDescriptor failed"));
        }
        auto timpl = std::make_unique<ArgumentTable::Impl>();
        timpl->table = tbl;
        timpl->max_buffers = max_buffers;
        return ArgumentTable(std::move(timpl));
    }
}

Result<TripleBufferedCommandRing> Metal4Device::create_command_ring(
    size_t ring_depth,
    uint32_t max_buffers,
    std::string_view label)
{
    if (ring_depth == 0) {
        return make_error(ErrorCode::InvalidArgument, "ring_depth must be >= 1");
    }
    auto fence = create_shared_event(std::string(label) + "_ring_fence");
    if (!fence) return std::unexpected(fence.error());

    std::vector<TripleBufferedCommandRing::Slot> slots;
    slots.reserve(ring_depth);
    for (size_t i = 0; i < ring_depth; ++i) {
        const std::string suffix = "_" + std::to_string(i);
        auto alloc = create_command_allocator(std::string(label) + "_alloc" + suffix);
        if (!alloc) return std::unexpected(alloc.error());
        auto cb = create_command_buffer(std::string(label) + "_cb" + suffix);
        if (!cb) return std::unexpected(cb.error());
        auto at = create_argument_table(max_buffers, 0, 0, std::string(label) + "_at" + suffix);
        if (!at) return std::unexpected(at.error());

        TripleBufferedCommandRing::Slot slot;
        slot.index = i;
        slot.allocator = std::move(*alloc);
        slot.command_buffer = std::move(*cb);
        slot.argument_table = std::move(*at);
        slot.in_flight_value = 0;
        slots.push_back(std::move(slot));
    }
    return TripleBufferedCommandRing(std::move(slots), std::move(*fence));
}

} // namespace octoling
