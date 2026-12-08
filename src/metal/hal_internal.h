#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "octoling/metal4_hal.hpp"

#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>

namespace octoling {

inline NSString* to_nsstring(std::string_view sv) {
    if (sv.empty()) return @"";
    return [[NSString alloc] initWithBytes:sv.data()
                                    length:sv.size()
                                  encoding:NSUTF8StringEncoding];
}

inline std::string from_nsstring(NSString* s) {
    if (!s) return {};
    const char* utf8 = s.UTF8String;
    return utf8 ? std::string(utf8) : std::string{};
}

inline std::string format_nserror(NSError* err, std::string_view fallback) {
    if (!err) return std::string(fallback);
    std::string desc = from_nsstring(err.localizedDescription);
    if (desc.empty()) return std::string(fallback);
    return desc;
}

inline MTLResourceOptions to_mtl_resource_options(BufferStorageMode mode, bool untracked) {
    MTLResourceOptions opts = (mode == BufferStorageMode::Shared)
                                  ? MTLResourceStorageModeShared
                                  : MTLResourceStorageModePrivate;
    if (untracked) {
        opts |= MTLResourceHazardTrackingModeUntracked;
    } else {
        opts |= MTLResourceHazardTrackingModeTracked;
    }
    return opts;
}

inline MTLStorageMode to_mtl_storage_mode(BufferStorageMode mode) {
    return (mode == BufferStorageMode::Shared) ? MTLStorageModeShared : MTLStorageModePrivate;
}

inline MTLMathMode to_mtl_math_mode(MathMode mode) {
    switch (mode) {
        case MathMode::Safe:    return MTLMathModeSafe;
        case MathMode::Relaxed: return MTLMathModeRelaxed;
        case MathMode::Fast:    return MTLMathModeFast;
    }
    return MTLMathModeSafe;
}

inline MTLLanguageVersion to_mtl_language_version(LanguageVersion ver) {
    switch (ver) {
        case LanguageVersion::MSL_4_0: return MTLLanguageVersion4_0;
        case LanguageVersion::MSL_4_1: return MTLLanguageVersion4_1;
    }
    return MTLLanguageVersion4_0;
}

inline MTL4VisibilityOptions to_mtl4_visibility(VisibilityOptions vis) {
    MTL4VisibilityOptions out = MTL4VisibilityOptionNone;
    const uint32_t bits = static_cast<uint32_t>(vis);
    if (bits & static_cast<uint32_t>(VisibilityOptions::Device)) {
        out |= MTL4VisibilityOptionDevice;
    }
    if (bits & static_cast<uint32_t>(VisibilityOptions::ResourceAlias)) {
        out |= MTL4VisibilityOptionResourceAlias;
    }
    return out;
}

inline MTLStages to_mtl_stages(PipelineStage stages) {
    MTLStages out = 0;
    const uint64_t bits = static_cast<uint64_t>(stages);
    if (bits & static_cast<uint64_t>(PipelineStage::Dispatch)) {
        out |= MTLStageDispatch;
    }
    if (bits & static_cast<uint64_t>(PipelineStage::Blit)) {
        out |= MTLStageBlit;
    }
    if (bits & static_cast<uint64_t>(PipelineStage::AccelerationStructure)) {
        out |= MTLStageAccelerationStructure;
    }
    if (bits & static_cast<uint64_t>(PipelineStage::MachineLearning)) {
        out |= MTLStageMachineLearning;
    }
    return out;
}

inline MTLSize to_mtl_size(Size3D s) {
    return MTLSizeMake(s.width, s.height, s.depth);
}

// -----------------------------------------------------------------------------
// PIMPL Implementations (ARC-managed Objective-C objects)
// -----------------------------------------------------------------------------
struct Metal4Device::Impl {
    id<MTLDevice> device = nil;
    DeviceInfo info;
};

struct MetalBuffer::Impl {
    id<MTLBuffer> buffer = nil;
    size_t logical_length = 0;
    BufferStorageMode storage_mode = BufferStorageMode::Shared;
    bool untracked = true;
    bool mlocked = false;
};

struct MetalHeap::Impl {
    id<MTLHeap> heap = nil;
    BufferStorageMode storage_mode = BufferStorageMode::Private;
    bool placement = false;
    bool untracked = true;
};

struct ResidencySet::Impl {
    id<MTLResidencySet> set = nil;
};

struct SharedEvent::Impl {
    id<MTLSharedEvent> event = nil;
};

struct CounterHeap::Impl {
    id<MTL4CounterHeap> heap = nil;
    uint64_t timestamp_freq_hz = 0;
};

struct ShaderLibrary::Impl {
    id<MTLLibrary> library = nil;
    std::string name;
    std::string cache_key;
    LanguageVersion effective_version = LanguageVersion::MSL_4_0;
    MathMode math_mode = MathMode::Relaxed;
};

struct ComputePipeline::Impl {
    id<MTLComputePipelineState> pso = nil;
    std::string label;
};

struct ShaderCompiler::Impl {
    id<MTLDevice> device = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTL4PipelineDataSetSerializer> serializer = nil;
    std::string architecture_name;
    std::filesystem::path archive_cache_dir;
    std::mutex archive_mu;
    std::unordered_map<std::string, id<MTL4Archive>> loaded_archives;
};

struct ArgumentTable::Impl {
    id<MTL4ArgumentTable> table = nil;
    uint32_t max_buffers = 0;
};

struct CommandAllocator::Impl {
    id<MTL4CommandAllocator> allocator = nil;
};

struct ComputeCommandEncoder::Impl {
    id<MTL4ComputeCommandEncoder> encoder = nil;
    bool ended = false;
    ~Impl() {
        if (encoder != nil && !ended) {
            [encoder endEncoding];
            ended = true;
        }
    }
};

struct CommandBuffer::Impl {
    id<MTL4CommandBuffer> buffer = nil;
};

struct CommandQueue::Impl {
    id<MTL4CommandQueue> queue = nil;
};

struct IOFileHandle::Impl {
    id<MTLIOFileHandle> handle = nil;
};

struct IOCommandBuffer::Impl {
    id<MTLIOCommandBuffer> buffer = nil;
    bool has_validation_error = false;
    std::string validation_error;
};

struct MetalIOQueue::Impl {
    id<MTLIOCommandQueue> queue = nil;
};

} // namespace octoling
