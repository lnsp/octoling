// Metal 4 + Apple M5 Max Hardware & SDK Smoke Probe
// Build:
//   clang++ -std=c++23 -O2 -fobjc-arc -framework Metal -framework Foundation \
//       probes/metal4_smoke.mm -o probes/metal4_smoke

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct GemmDims {
    int32_t M;
    int32_t N;
    int32_t K;
};

static id<MTLComputePipelineState> make_mtl4_pipeline(
    id<MTL4Compiler> compiler,
    id<MTLLibrary> lib,
    NSString* fn_name,
    MTLSize req_tg = MTLSizeMake(0, 0, 0),
    id<MTL4Archive> archive = nil)
{
    MTL4LibraryFunctionDescriptor* fnDesc = [MTL4LibraryFunctionDescriptor new];
    fnDesc.library = lib;
    fnDesc.name = fn_name;

    MTL4ComputePipelineDescriptor* pipeDesc = [MTL4ComputePipelineDescriptor new];
    pipeDesc.label = fn_name;
    pipeDesc.computeFunctionDescriptor = fnDesc;
    if (req_tg.width > 0) {
        pipeDesc.requiredThreadsPerThreadgroup = req_tg;
    }

    MTL4CompilerTaskOptions* taskOpts = nil;
    if (archive != nil) {
        taskOpts = [MTL4CompilerTaskOptions new];
        taskOpts.lookupArchives = @[archive];
    }

    NSError* err = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pipeDesc
                                                                  compilerTaskOptions:taskOpts
                                                                                error:&err];
    if (!pso) {
        std::fprintf(stderr, "Pipeline creation failed for %s: %s\n",
                     fn_name.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static uint16_t float_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

static uint16_t float_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static float fp16_to_float(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string shader_path = "probes/metal4_smoke.metal";
        if (argc > 1) shader_path = argv[1];

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "ERROR: MTLCreateSystemDefaultDevice() returned nil\n");
            return 1;
        }

        // =====================================================================
        // 1. Device & Feature Query
        // =====================================================================
        std::printf("=== 1. Metal Device Info ===\n");
        std::printf("name:                           %s\n", device.name.UTF8String);
        std::printf("architecture.name:              %s\n", device.architecture.name.UTF8String);
        std::printf("registryID:                     0x%llx\n", device.registryID);
        std::printf("hasUnifiedMemory:               %s\n", device.hasUnifiedMemory ? "YES" : "NO");
        std::printf("recommendedMaxWorkingSetSize:   %llu bytes (%.2f GiB)\n",
                    device.recommendedMaxWorkingSetSize,
                    double(device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0));
        std::printf("maxBufferLength:                %lu bytes (%.2f GiB)\n",
                    (unsigned long)device.maxBufferLength,
                    double(device.maxBufferLength) / (1024.0 * 1024.0 * 1024.0));
        std::printf("maxThreadgroupMemoryLength:     %lu bytes (%lu KiB)\n",
                    (unsigned long)device.maxThreadgroupMemoryLength,
                    (unsigned long)(device.maxThreadgroupMemoryLength / 1024));
        MTLSize maxTPG = device.maxThreadsPerThreadgroup;
        std::printf("maxThreadsPerThreadgroup:       (%lu, %lu, %lu)\n",
                    (unsigned long)maxTPG.width, (unsigned long)maxTPG.height, (unsigned long)maxTPG.depth);
        std::printf("supportsFamily(Apple7):         %s\n", [device supportsFamily:MTLGPUFamilyApple7] ? "YES" : "NO");
        std::printf("supportsFamily(Apple8):         %s\n", [device supportsFamily:MTLGPUFamilyApple8] ? "YES" : "NO");
        std::printf("supportsFamily(Apple9):         %s\n", [device supportsFamily:MTLGPUFamilyApple9] ? "YES" : "NO");
        std::printf("supportsFamily(Apple10):        %s\n", [device supportsFamily:MTLGPUFamilyApple10] ? "YES" : "NO");
        std::printf("supportsFamily(Apple11):        %s\n", [device supportsFamily:MTLGPUFamilyApple11] ? "YES" : "NO");
        std::printf("supportsFamily(Metal3):         %s\n", [device supportsFamily:MTLGPUFamilyMetal3] ? "YES" : "NO");
        std::printf("supportsFamily(Metal4):         %s\n", [device supportsFamily:MTLGPUFamilyMetal4] ? "YES" : "NO");
        std::printf("supportsDynamicLibraries:       %s\n", device.supportsDynamicLibraries ? "YES" : "NO");
        std::printf("supportsFunctionPointers:       %s\n", device.supportsFunctionPointers ? "YES" : "NO");
        std::printf("supportsRaytracing:             %s\n", device.supportsRaytracing ? "YES" : "NO");

        uint64_t tsFreq = [device queryTimestampFrequency];
        NSUInteger tsEntrySize = [device sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp];
        std::printf("queryTimestampFrequency:        %llu Hz (%.3f MHz)\n", tsFreq, double(tsFreq) / 1e6);
        std::printf("sizeOfCounterHeapEntry(TS):     %lu bytes\n", (unsigned long)tsEntrySize);

        NSProcessInfo* pi = [NSProcessInfo processInfo];
        std::printf("NSProcessInfo.thermalState:     %ld (0=nominal,1=fair,2=serious,3=critical)\n", (long)pi.thermalState);
        std::printf("NSProcessInfo.physicalMemory:   %llu bytes (%.2f GiB)\n",
                    pi.physicalMemory, double(pi.physicalMemory) / (1024.0 * 1024.0 * 1024.0));

        // Metal 3 counterSets check
        std::printf("MTL3 counterSets (%lu):         ", (unsigned long)device.counterSets.count);
        for (id<MTLCounterSet> cs in device.counterSets) {
            std::printf("%s ", cs.name.UTF8String);
        }
        std::printf("\n");

        // =====================================================================
        // 2. Load MSL Source & Test Dual Compilation (Safe vs Relaxed) via MTL4Compiler
        // =====================================================================
        std::printf("\n=== 2. MTL4Compiler Dual Library Build + Binary Archive Serialization ===\n");
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path.c_str()]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::fprintf(stderr, "Failed to read %s: %s\n", shader_path.c_str(), err.localizedDescription.UTF8String);
            return 1;
        }

        // Attach a pipeline dataset serializer to verify binary archive caching
        MTL4PipelineDataSetSerializerDescriptor* serDesc = [MTL4PipelineDataSetSerializerDescriptor new];
        serDesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> serializer = [device newPipelineDataSetSerializerWithDescriptor:serDesc];

        MTL4CompilerDescriptor* compDesc = [MTL4CompilerDescriptor new];
        compDesc.label = @"smoke_compiler";
        compDesc.pipelineDataSetSerializer = serializer;
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:compDesc error:&err];
        if (!compiler) {
            std::fprintf(stderr, "newCompilerWithDescriptor failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        // Safe library (MTLMathModeSafe + Precise + SAFE_MATH_BUILD -> #pragma STDC FP_CONTRACT OFF)
        MTLCompileOptions* safeOpts = [MTLCompileOptions new];
        safeOpts.languageVersion = MTLLanguageVersion4_0;
        safeOpts.mathMode = MTLMathModeSafe;
        safeOpts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        safeOpts.preprocessorMacros = @{ @"SAFE_MATH_BUILD": @1 };

        MTL4LibraryDescriptor* safeLibDesc = [MTL4LibraryDescriptor new];
        safeLibDesc.name = @"smoke_safe";
        safeLibDesc.source = src;
        safeLibDesc.options = safeOpts;
        id<MTLLibrary> safeLib = [compiler newLibraryWithDescriptor:safeLibDesc error:&err];
        if (!safeLib) {
            std::fprintf(stderr, "Safe library compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        std::printf("Compiled safe library (MTL4.0, MTLMathModeSafe, FP_CONTRACT OFF): OK (%lu functions)\n",
                    (unsigned long)safeLib.functionNames.count);

        // Relaxed library (MTLMathModeRelaxed + Fast, MSL 4.1 test too!)
        MTLCompileOptions* relaxedOpts = [MTLCompileOptions new];
        relaxedOpts.languageVersion = MTLLanguageVersion4_1;
        relaxedOpts.mathMode = MTLMathModeRelaxed;
        relaxedOpts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;

        MTL4LibraryDescriptor* relaxedLibDesc = [MTL4LibraryDescriptor new];
        relaxedLibDesc.name = @"smoke_relaxed";
        relaxedLibDesc.source = src;
        relaxedLibDesc.options = relaxedOpts;
        id<MTLLibrary> relaxedLib = [compiler newLibraryWithDescriptor:relaxedLibDesc error:&err];
        if (!relaxedLib) {
            std::fprintf(stderr, "Relaxed library (MSL 4.1) compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        std::printf("Compiled relaxed library (MTL4.1, MTLMathModeRelaxed):            OK (%lu functions)\n",
                    (unsigned long)relaxedLib.functionNames.count);

        // Build pipelines
        id<MTLComputePipelineState> psoFmaSafe    = make_mtl4_pipeline(compiler, safeLib, @"fma_contract_test");
        id<MTLComputePipelineState> psoFmaRelaxed = make_mtl4_pipeline(compiler, relaxedLib, @"fma_contract_test");
        id<MTLComputePipelineState> psoProducer   = make_mtl4_pipeline(compiler, safeLib, @"barrier_producer");
        id<MTLComputePipelineState> psoConsumer   = make_mtl4_pipeline(compiler, safeLib, @"barrier_consumer");
        id<MTLComputePipelineState> psoBwCopy     = make_mtl4_pipeline(compiler, relaxedLib, @"bw_copy_vec4");

        // CooperativeTensor / matmul2d pipelines (note requiredThreadsPerThreadgroup = 128 for 4 simdgroups)
        MTLSize tg128 = MTLSizeMake(128, 1, 1);
        id<MTLComputePipelineState> psoFp16       = make_mtl4_pipeline(compiler, relaxedLib, @"matmul2d_fp16_nt", tg128);
        id<MTLComputePipelineState> psoFp16Big    = make_mtl4_pipeline(compiler, relaxedLib, @"matmul2d_fp16_128x64_nt", tg128);
        id<MTLComputePipelineState> psoBf16       = make_mtl4_pipeline(compiler, relaxedLib, @"matmul2d_bf16_nt", tg128);
        id<MTLComputePipelineState> psoInt8       = make_mtl4_pipeline(compiler, relaxedLib, @"matmul2d_int8_nt", tg128);
        id<MTLComputePipelineState> psoInt8Big    = make_mtl4_pipeline(compiler, relaxedLib, @"matmul2d_int8_128x64_nt", tg128);
        id<MTLComputePipelineState> psoFp16Int8   = make_mtl4_pipeline(compiler, relaxedLib, @"matmul2d_fp16_int8_nt", tg128);

        if (!psoFmaSafe || !psoFmaRelaxed || !psoProducer || !psoConsumer || !psoBwCopy ||
            !psoFp16 || !psoFp16Big || !psoBf16 || !psoInt8 || !psoInt8Big || !psoFp16Int8) {
            return 1;
        }
        std::printf("matmul2d_fp16_nt threadExecutionWidth=%lu maxTotalThreads=%lu staticTGMem=%lu\n",
                    (unsigned long)psoFp16.threadExecutionWidth,
                    (unsigned long)psoFp16.maxTotalThreadsPerThreadgroup,
                    (unsigned long)psoFp16.staticThreadgroupMemoryLength);
        std::printf("matmul2d_int8_nt threadExecutionWidth=%lu maxTotalThreads=%lu staticTGMem=%lu\n",
                    (unsigned long)psoInt8.threadExecutionWidth,
                    (unsigned long)psoInt8.maxTotalThreadsPerThreadgroup,
                    (unsigned long)psoInt8.staticThreadgroupMemoryLength);

        // Serialize pipeline binaries to disk & reload as MTL4Archive
        NSURL* archiveURL = [NSURL fileURLWithPath:@"probes/smoke_cache.mtl4archive"];
        BOOL serOK = [serializer serializeAsArchiveAndFlushToURL:archiveURL error:&err];
        if (!serOK) {
            std::printf("MTL4PipelineDataSetSerializer flush failed: %s\n", err.localizedDescription.UTF8String);
        } else {
            id<MTL4Archive> reloaded = [device newArchiveWithURL:archiveURL error:&err];
            std::printf("MTL4PipelineDataSetSerializer -> MTL4Archive reload:              %s\n",
                        reloaded ? "OK" : (err ? err.localizedDescription.UTF8String : "FAILED"));
        }

        // =====================================================================
        // 3. Metal 4 Queue, Allocator, ArgumentTable, ResidencySet, CounterHeap, SharedEvent
        // =====================================================================
        std::printf("\n=== 3. Metal 4 Runtime Primitives & Correctness Checks ===\n");
        id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [device newCommandAllocator];
        id<MTL4CommandBuffer> cmdBuf = [device newCommandBuffer];

        MTL4ArgumentTableDescriptor* atDesc = [MTL4ArgumentTableDescriptor new];
        atDesc.maxBufferBindCount = 8;
        atDesc.initializeBindings = YES;
        id<MTL4ArgumentTable> argTable = [device newArgumentTableWithDescriptor:atDesc error:&err];

        MTL4CounterHeapDescriptor* chDesc = [MTL4CounterHeapDescriptor new];
        chDesc.type = MTL4CounterHeapTypeTimestamp;
        chDesc.count = 32;
        id<MTL4CounterHeap> counterHeap = [device newCounterHeapWithDescriptor:chDesc error:&err];

        id<MTLSharedEvent> sharedEvent = [device newSharedEvent];
        uint64_t eventVal = 0;

        // Also verify Metal 3 MTLCounterSampleBuffer creation works
        if (device.counterSets.count > 0) {
            MTLCounterSampleBufferDescriptor* csbDesc = [MTLCounterSampleBufferDescriptor new];
            csbDesc.counterSet = device.counterSets[0];
            csbDesc.label = @"smoke_csb";
            csbDesc.storageMode = MTLStorageModeShared;
            csbDesc.sampleCount = 4;
            id<MTLCounterSampleBuffer> csb = [device newCounterSampleBufferWithDescriptor:csbDesc error:&err];
            std::printf("MTL3 MTLCounterSampleBuffer creation (%s):   %s\n",
                        device.counterSets[0].name.UTF8String, csb ? "OK" : "FAILED");
        }

        // Verify MTLIOCommandQueue + MTLIOFileHandle
        MTLIOCommandQueueDescriptor* ioDesc = [MTLIOCommandQueueDescriptor new];
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.priority = MTLIOPriorityHigh;
        id<MTLIOCommandQueue> ioQueue = [device newIOCommandQueueWithDescriptor:ioDesc error:&err];
        id<MTLIOFileHandle> ioHandle = [device newIOFileHandleWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:shader_path.c_str()]] error:&err];
        id<MTLBuffer> ioBuf = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        if (ioQueue && ioHandle) {
            id<MTLIOCommandBuffer> ioCmd = [ioQueue commandBuffer];
            [ioCmd loadBuffer:ioBuf offset:0 size:256 sourceHandle:ioHandle sourceHandleOffset:0];
            [ioCmd commit];
            [ioCmd waitUntilCompleted];
            bool ioMatch = (std::memcmp(ioBuf.contents, "#include <metal_stdlib>", 23) == 0);
            std::printf("MTLIOCommandQueue loadBuffer test:                              %s (status=%ld)\n",
                        ioMatch ? "PASS" : "FAIL", (long)ioCmd.status);
        } else {
            std::printf("MTLIOCommandQueue creation FAILED: %s\n", err.localizedDescription.UTF8String);
        }

        // Buffers for FMA contract test + barrier test
        id<MTLBuffer> bufA   = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB   = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC   = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOutSafe    = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOutRelaxed = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];

        float* pA = (float*)bufA.contents;
        float* pB = (float*)bufB.contents;
        float* pC = (float*)bufC.contents;
        for (int i = 0; i < 16; ++i) {
            pA[i] = 1.0f + std::ldexp(1.0f, -23); // 1 + 2^-23
            pB[i] = 1.0f - std::ldexp(1.0f, -23); // 1 - 2^-23
            pC[i] = -1.0f;
        }

        const uint32_t barCount = 1u << 18; // 262,144 uints = 1 MiB
        id<MTLBuffer> bufBarMid   = [device newBufferWithLength:barCount * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufBarOut   = [device newBufferWithLength:barCount * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufBarCount = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        *(uint32_t*)bufBarCount.contents = barCount;

        // Residency Set
        MTLResidencySetDescriptor* rsDesc = [MTLResidencySetDescriptor new];
        rsDesc.label = @"smoke_residency";
        rsDesc.initialCapacity = 32;
        id<MTLResidencySet> resSet = [device newResidencySetWithDescriptor:rsDesc error:&err];
        id<MTLAllocation> initAllocs[] = { bufA, bufB, bufC, bufOutSafe, bufOutRelaxed, bufBarMid, bufBarOut, bufBarCount };
        [resSet addAllocations:initAllocs count:8];
        [resSet commit];
        [resSet requestResidency];
        [queue addResidencySet:resSet];

        // Encode FMA test (safe + relaxed) + Producer -> barrierAfterEncoderStages -> Consumer in ONE encoder!
        [alloc reset];
        [cmdBuf beginCommandBufferWithAllocator:alloc];
        [cmdBuf writeTimestampIntoHeap:counterHeap atIndex:0];

        id<MTL4ComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:counterHeap atIndex:1];
        [enc setArgumentTable:argTable];

        // Dispatch 1: Safe FMA test
        [argTable setAddress:bufA.gpuAddress atIndex:0];
        [argTable setAddress:bufB.gpuAddress atIndex:1];
        [argTable setAddress:bufC.gpuAddress atIndex:2];
        [argTable setAddress:bufOutSafe.gpuAddress atIndex:3];
        [enc setComputePipelineState:psoFmaSafe];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];

        // Dispatch 2: Relaxed FMA test
        [argTable setAddress:bufOutRelaxed.gpuAddress atIndex:3];
        [enc setComputePipelineState:psoFmaRelaxed];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];

        // Dispatch 3: Barrier producer
        [argTable setAddress:bufBarMid.gpuAddress atIndex:0];
        [argTable setAddress:bufBarCount.gpuAddress atIndex:1];
        [enc setComputePipelineState:psoProducer];
        [enc dispatchThreadgroups:MTLSizeMake(barCount / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Intra-encoder device-visibility barrier!
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];

        // Dispatch 4: Barrier consumer
        [argTable setAddress:bufBarMid.gpuAddress atIndex:0];
        [argTable setAddress:bufBarOut.gpuAddress atIndex:1];
        [argTable setAddress:bufBarCount.gpuAddress atIndex:2];
        [enc setComputePipelineState:psoConsumer];
        [enc dispatchThreadgroups:MTLSizeMake(barCount / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:counterHeap atIndex:2];
        [enc endEncoding];
        [cmdBuf writeTimestampIntoHeap:counterHeap atIndex:3];
        [cmdBuf endCommandBuffer];

        __block double fbStart = 0.0, fbEnd = 0.0;
        MTL4CommitOptions* commitOpts = [MTL4CommitOptions new];
        [commitOpts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            fbStart = fb.GPUStartTime;
            fbEnd = fb.GPUEndTime;
        }];

        id<MTL4CommandBuffer> cbs[] = { cmdBuf };
        [queue commit:cbs count:1 options:commitOpts];
        [queue signalEvent:sharedEvent value:++eventVal];
        BOOL waitOK = [sharedEvent waitUntilSignaledValue:eventVal timeoutMS:5000];

        float safeVal = ((float*)bufOutSafe.contents)[0];
        float relaxedVal = ((float*)bufOutRelaxed.contents)[0];
        uint32_t* barOutPtr = (uint32_t*)bufBarOut.contents;
        uint32_t barErrors = 0;
        for (uint32_t i = 0; i < barCount; ++i) {
            uint32_t rev = barCount - 1u - i;
            uint32_t exp = (rev * 7u + 13u) ^ 0xA5A5A5A5u;
            if (barOutPtr[i] != exp) ++barErrors;
        }

        NSData* tsData = [counterHeap resolveCounterRange:NSMakeRange(0, 4)];
        const MTL4TimestampHeapEntry* ts = (const MTL4TimestampHeapEntry*)tsData.bytes;
        double cbUs = double(ts[3].timestamp - ts[0].timestamp) * 1e6 / double(tsFreq);
        double encUs = double(ts[2].timestamp - ts[1].timestamp) * 1e6 / double(tsFreq);

        std::printf("MTLSharedEvent wait:                                            %s (allocSize=%llu B)\n",
                    waitOK ? "PASS" : "TIMEOUT", [alloc allocatedSize]);
        std::printf("FP_CONTRACT OFF (Safe) result:                                  %.9e (expected 0.0f -> %s)\n",
                    safeVal, (safeVal == 0.0f) ? "PASS" : "FAIL");
        std::printf("FMA contracted (Relaxed) result:                                %.9e (expected -1.4210855e-14f -> %s)\n",
                    relaxedVal, (std::fabs(relaxedVal + std::ldexp(1.0f, -46)) < 1e-18f) ? "PASS" : "FAIL");
        std::printf("barrierAfterEncoderStages (262,144 cross-TG reads):             %s (errors=%u)\n",
                    barErrors == 0 ? "PASS" : "FAIL", barErrors);
        std::printf("MTL4CounterHeap timestamps:                                     cmdBuf=%.2f us, enc=%.2f us\n", cbUs, encUs);
        std::printf("MTL4CommitFeedback GPU time:                                    %.2f us\n", (fbEnd - fbStart) * 1e6);

        // =====================================================================
        // 4. Memory Bandwidth Microbenchmark (256 MiB Read + 256 MiB Write = 512 MiB)
        // =====================================================================
        std::printf("\n=== 4. Unified Memory Streaming Bandwidth Microbenchmark ===\n");
        const size_t bwBytes = 256ull * 1024 * 1024;
        const uint32_t nVec4 = uint32_t(bwBytes / 16);
        id<MTLBuffer> bwSrc = [device newBufferWithLength:bwBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bwDst = [device newBufferWithLength:bwBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bwCnt = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        std::memset(bwSrc.contents, 0x3C, bwBytes);
        std::memset(bwDst.contents, 0x00, bwBytes);
        *(uint32_t*)bwCnt.contents = nVec4;

        id<MTLAllocation> bwAllocs[] = { bwSrc, bwDst, bwCnt };
        [resSet addAllocations:bwAllocs count:3];
        [resSet commit];

        const int bwIters = 10;
        double bestBwGBs = 0.0;
        double sumBwMs = 0.0;
        for (int it = -2; it < bwIters; ++it) {
            [alloc reset];
            [cmdBuf beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> e = [cmdBuf computeCommandEncoder];
            [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:counterHeap atIndex:0];
            [e setArgumentTable:argTable];
            [argTable setAddress:bwSrc.gpuAddress atIndex:0];
            [argTable setAddress:bwDst.gpuAddress atIndex:1];
            [argTable setAddress:bwCnt.gpuAddress atIndex:2];
            [e setComputePipelineState:psoBwCopy];
            // 40 cores * 16 TGs/core = 640 TGs of 256 threads
            [e dispatchThreadgroups:MTLSizeMake(640, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:counterHeap atIndex:1];
            [e endEncoding];
            [cmdBuf endCommandBuffer];

            id<MTL4CommandBuffer> c[] = { cmdBuf };
            [queue commit:c count:1];
            [queue signalEvent:sharedEvent value:++eventVal];
            [sharedEvent waitUntilSignaledValue:eventVal timeoutMS:10000];

            if (it >= 0) {
                NSData* d = [counterHeap resolveCounterRange:NSMakeRange(0, 2)];
                const MTL4TimestampHeapEntry* t = (const MTL4TimestampHeapEntry*)d.bytes;
                double sec = double(t[1].timestamp - t[0].timestamp) / double(tsFreq);
                double gbs = (double(bwBytes) * 2.0 / 1e9) / sec;
                if (gbs > bestBwGBs) bestBwGBs = gbs;
                sumBwMs += sec * 1e3;
            }
        }
        double avgBwGBs = (double(bwBytes) * 2.0 / 1e9) / ((sumBwMs / bwIters) / 1e3);
        std::printf("256 MiB copy (512 MB R+W): avg=%.1f GB/s, peak=%.1f GB/s (vs 614 GB/s theoretical = %.1f%%)\n",
                    avgBwGBs, bestBwGBs, 100.0 * bestBwGBs / 614.0);

        // =====================================================================
        // 5. Neural Accelerator matmul2d Correctness & TFLOPS/TOPS Benchmark
        // =====================================================================
        std::printf("\n=== 5. Neural Accelerator matmul2d Verification & Roofline (M=N=K=4096) ===\n");
        const int32_t M = 4096, N = 4096, K = 4096;
        id<MTLBuffer> gemmDimsBuf = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        *(GemmDims*)gemmDimsBuf.contents = GemmDims{M, N, K};

        id<MTLBuffer> matA16 = [device newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> matB16 = [device newBufferWithLength:size_t(N) * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> matA8  = [device newBufferWithLength:size_t(M) * K     options:MTLResourceStorageModeShared];
        id<MTLBuffer> matB8  = [device newBufferWithLength:size_t(N) * K     options:MTLResourceStorageModeShared];
        id<MTLBuffer> matC32 = [device newBufferWithLength:size_t(M) * N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> matC16 = [device newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];

        id<MTLAllocation> gemmAllocs[] = { gemmDimsBuf, matA16, matB16, matA8, matB8, matC32, matC16 };
        [resSet addAllocations:gemmAllocs count:7];
        [resSet commit];

        // Fill deterministic small integer values so exact dot products are easy to verify
        uint16_t* a16 = (uint16_t*)matA16.contents;
        uint16_t* b16 = (uint16_t*)matB16.contents;
        int8_t* a8 = (int8_t*)matA8.contents;
        int8_t* b8 = (int8_t*)matB8.contents;
        for (size_t i = 0; i < size_t(M) * K; ++i) {
            int v = int((i * 17 + 3) % 5) - 2; // {-2,-1,0,1,2}
            a16[i] = float_to_fp16(float(v) * 0.25f);
            a8[i]  = int8_t(v);
        }
        for (size_t i = 0; i < size_t(N) * K; ++i) {
            int v = int((i * 31 + 7) % 5) - 2;
            b16[i] = float_to_fp16(float(v) * 0.25f);
            b8[i]  = int8_t(v);
        }

        auto bench_gemm = [&](const char* label, id<MTLComputePipelineState> pso,
                              id<MTLBuffer> bA, id<MTLBuffer> bB, id<MTLBuffer> bC,
                              int tileM, int tileN, int iters) -> double {
            double bestOps = 0.0;
            double totalSec = 0.0;
            const double flops = 2.0 * double(M) * double(N) * double(K);
            for (int it = -2; it < iters; ++it) {
                [alloc reset];
                [cmdBuf beginCommandBufferWithAllocator:alloc];
                id<MTL4ComputeCommandEncoder> e = [cmdBuf computeCommandEncoder];
                [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:counterHeap atIndex:0];
                [e setArgumentTable:argTable];
                [argTable setAddress:bA.gpuAddress atIndex:0];
                [argTable setAddress:bB.gpuAddress atIndex:1];
                [argTable setAddress:bC.gpuAddress atIndex:2];
                [argTable setAddress:gemmDimsBuf.gpuAddress atIndex:3];
                [e setComputePipelineState:pso];
                [e dispatchThreadgroups:MTLSizeMake(N / tileN, M / tileM, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:counterHeap atIndex:1];
                [e endEncoding];
                [cmdBuf endCommandBuffer];

                id<MTL4CommandBuffer> c[] = { cmdBuf };
                [queue commit:c count:1];
                [queue signalEvent:sharedEvent value:++eventVal];
                [sharedEvent waitUntilSignaledValue:eventVal timeoutMS:10000];

                if (it >= 0) {
                    NSData* d = [counterHeap resolveCounterRange:NSMakeRange(0, 2)];
                    const MTL4TimestampHeapEntry* t = (const MTL4TimestampHeapEntry*)d.bytes;
                    double sec = double(t[1].timestamp - t[0].timestamp) / double(tsFreq);
                    double tops = (flops / 1e12) / sec;
                    if (tops > bestOps) bestOps = tops;
                    totalSec += sec;
                }
            }
            double avgTops = (flops / 1e12) / (totalSec / iters);
            std::printf("%-34s avg=%6.2f TFLOPS/TOPS, peak=%6.2f TFLOPS/TOPS (%.2f ms)\n",
                        label, avgTops, bestOps, (totalSec / iters) * 1e3);
            return bestOps;
        };

        // 5a. FP16 x FP16 -> FP32
        bench_gemm("FP16 x FP16 -> FP32 (64x64)", psoFp16, matA16, matB16, matC32, 64, 64, 8);
        {
            // Verify spot-check against CPU
            float maxErr = 0.0f;
            float* c32 = (float*)matC32.contents;
            for (int row : {0, 17, 1023, 4095}) {
                for (int col : {0, 33, 2049, 4095}) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += double(fp16_to_float(a16[size_t(row) * K + k])) *
                               double(fp16_to_float(b16[size_t(col) * K + k]));
                    }
                    float got = c32[size_t(row) * N + col];
                    float e = std::fabs(got - float(ref));
                    if (e > maxErr) maxErr = e;
                }
            }
            std::printf("  FP16xFP16->FP32 spot-check maxErr=%.6f -> %s\n", maxErr, maxErr < 1e-3f ? "PASS" : "FAIL");
        }

        // 5b. FP16 x FP16 -> FP16 (128x64)
        bench_gemm("FP16 x FP16 -> FP16 (128x64)", psoFp16Big, matA16, matB16, matC16, 128, 64, 8);

        // 5c. INT8 x INT8 -> INT32 (64x64 and 128x64)
        bench_gemm("INT8 x INT8 -> INT32 (64x64)", psoInt8, matA8, matB8, matC32, 64, 64, 8);
        {
            int32_t maxErr = 0;
            int32_t* c32 = (int32_t*)matC32.contents;
            for (int row : {0, 17, 1023, 4095}) {
                for (int col : {0, 33, 2049, 4095}) {
                    int32_t ref = 0;
                    for (int k = 0; k < K; ++k) {
                        ref += int32_t(a8[size_t(row) * K + k]) * int32_t(b8[size_t(col) * K + k]);
                    }
                    int32_t got = c32[size_t(row) * N + col];
                    int32_t e = std::abs(got - ref);
                    if (e > maxErr) maxErr = e;
                }
            }
            std::printf("  INT8xINT8->INT32 spot-check maxErr=%d -> %s\n", maxErr, maxErr == 0 ? "PASS (BIT-EXACT)" : "FAIL");
        }
        bench_gemm("INT8 x INT8 -> INT32 (128x64)", psoInt8Big, matA8, matB8, matC32, 128, 64, 8);

        // 5d. Mixed FP16 x INT8 -> FP32 (verify cliff!)
        bench_gemm("FP16 x INT8 -> FP32 (64x64 mixed)", psoFp16Int8, matA16, matB8, matC32, 64, 64, 8);

        // 5e. BF16 x BF16 -> FP32
        for (size_t i = 0; i < size_t(M) * K; ++i) {
            int v = int((i * 17 + 3) % 5) - 2;
            a16[i] = float_to_bf16(float(v) * 0.25f);
        }
        for (size_t i = 0; i < size_t(N) * K; ++i) {
            int v = int((i * 31 + 7) % 5) - 2;
            b16[i] = float_to_bf16(float(v) * 0.25f);
        }
        bench_gemm("BF16 x BF16 -> FP32 (64x64)", psoBf16, matA16, matB16, matC32, 64, 64, 8);

        // =====================================================================
        // 6. macOS 27.2 Packed Numeric Format Probe (FP8 E4M3, FP4 E2M1, INT4, Blockwise UE8M0)
        // =====================================================================
        std::printf("\n=== 6. macOS 27.2 / MSL 4.1 Packed Format Hardware Probe on M5 Max ===\n");
        auto probe_format = [&](const char* name, NSString* body, bool run_bench, size_t aBytes, size_t bBytes, bool with_scales) {
            NSString* code = [NSString stringWithFormat:
                @"#include <metal_stdlib>\n"
                @"#include <metal_tensor>\n"
                @"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                @"using namespace metal;\n"
                @"using namespace mpp::tensor_ops;\n"
                @"struct GemmDims { int32_t M; int32_t N; int32_t K; };\n"
                @"%@\n", body];

            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_1;
            opts.mathMode = MTLMathModeRelaxed;
            MTL4LibraryDescriptor* ld = [MTL4LibraryDescriptor new];
            ld.name = [NSString stringWithUTF8String:name];
            ld.source = code;
            ld.options = opts;
            NSError* perr = nil;
            id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ld error:&perr];
            if (!lib) {
                std::printf("  %-38s COMPILE FAILED: %s\n", name, perr.localizedDescription.UTF8String);
                return;
            }
            MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = lib;
            fd.name = @"probe_k";
            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = fd;
            pd.requiredThreadsPerThreadgroup = MTLSizeMake(128, 1, 1);
            id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                          compilerTaskOptions:nil
                                                                                        error:&perr];
            if (!pso) {
                std::printf("  %-38s PIPELINE FAILED: %s\n", name, perr.localizedDescription.UTF8String);
                return;
            }
            if (!run_bench) {
                std::printf("  %-38s COMPILE+PIPELINE OK\n", name);
                return;
            }
            // Benchmark on M=N=K=4096
            id<MTLBuffer> pA = [device newBufferWithLength:aBytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> pB = [device newBufferWithLength:bBytes options:MTLResourceStorageModeShared];
            std::memset(pA.contents, 0x38, aBytes); // valid non-NaN pattern
            std::memset(pB.contents, 0x38, bBytes);
            id<MTLBuffer> pScA = nil, pScB = nil;
            if (with_scales) {
                size_t scBytes = size_t(M) * (K / 32);
                pScA = [device newBufferWithLength:scBytes options:MTLResourceStorageModeShared];
                pScB = [device newBufferWithLength:scBytes options:MTLResourceStorageModeShared];
                std::memset(pScA.contents, 127, scBytes); // UE8M0 2^0 = 1.0
                std::memset(pScB.contents, 127, scBytes);
                id<MTLAllocation> a[] = { pA, pB, pScA, pScB };
                [resSet addAllocations:a count:4];
            } else {
                id<MTLAllocation> a[] = { pA, pB };
                [resSet addAllocations:a count:2];
            }
            [resSet commit];

            double bestTops = 0.0;
            const double flops = 2.0 * double(M) * double(N) * double(K);
            for (int it = -1; it < 5; ++it) {
                [alloc reset];
                [cmdBuf beginCommandBufferWithAllocator:alloc];
                id<MTL4ComputeCommandEncoder> e = [cmdBuf computeCommandEncoder];
                [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:counterHeap atIndex:0];
                [e setArgumentTable:argTable];
                [argTable setAddress:pA.gpuAddress atIndex:0];
                [argTable setAddress:pB.gpuAddress atIndex:1];
                [argTable setAddress:matC32.gpuAddress atIndex:2];
                [argTable setAddress:gemmDimsBuf.gpuAddress atIndex:3];
                if (with_scales) {
                    [argTable setAddress:pScA.gpuAddress atIndex:4];
                    [argTable setAddress:pScB.gpuAddress atIndex:5];
                }
                [e setComputePipelineState:pso];
                [e dispatchThreadgroups:MTLSizeMake(N / 64, M / 64, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:counterHeap atIndex:1];
                [e endEncoding];
                [cmdBuf endCommandBuffer];

                id<MTL4CommandBuffer> c[] = { cmdBuf };
                [queue commit:c count:1];
                [queue signalEvent:sharedEvent value:++eventVal];
                BOOL ok = [sharedEvent waitUntilSignaledValue:eventVal timeoutMS:10000];
                if (!ok) {
                    std::printf("  %-38s GPU TIMEOUT\n", name);
                    return;
                }
                if (it >= 0) {
                    NSData* d = [counterHeap resolveCounterRange:NSMakeRange(0, 2)];
                    const MTL4TimestampHeapEntry* t = (const MTL4TimestampHeapEntry*)d.bytes;
                    double sec = double(t[1].timestamp - t[0].timestamp) / double(tsFreq);
                    double tops = (flops / 1e12) / sec;
                    if (tops > bestTops) bestTops = tops;
                }
            }
            std::printf("  %-38s RUN OK! peak=%6.2f TFLOPS/TOPS\n", name, bestTops);
        };

        probe_format("INT8 x INT4 -> INT32",
            @"kernel void probe_k(device int8_t* A [[buffer(0)]], device uchar* B [[buffer(1)]], device int32_t* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
            @"  int32_t m0 = tgid.y * 64, n0 = tgid.x * 64;\n"
            @"  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(A + int64_t(m0)*d.K, dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline> tB(B + int64_t(n0)*(d.K/2), dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(C + int64_t(m0)*d.N + n0, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, d.N});\n"
            @"  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
            @"  matmul2d<desc, execution_simdgroups<4>> op; op.run(tA, tB, tC);\n"
            @"}", true, size_t(M)*K, size_t(N)*K/2, false);

        probe_format("FP16 x FP4_E2M1 -> FP32",
            @"kernel void probe_k(device half* A [[buffer(0)]], device uchar* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
            @"  int32_t m0 = tgid.y * 64, n0 = tgid.x * 64;\n"
            @"  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A + int64_t(m0)*d.K, dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline> tB(B + int64_t(n0)*(d.K/2), dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C + int64_t(m0)*d.N + n0, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, d.N});\n"
            @"  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
            @"  matmul2d<desc, execution_simdgroups<4>> op; op.run(tA, tB, tC);\n"
            @"}", true, size_t(M)*K*2, size_t(N)*K/2, false);

        probe_format("FP8_E4M3 x FP8_E4M3 -> FP32",
            @"kernel void probe_k(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
            @"  int32_t m0 = tgid.y * 64, n0 = tgid.x * 64;\n"
            @"  tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tA(A + int64_t(m0)*d.K, dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB(B + int64_t(n0)*d.K, dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C + int64_t(m0)*d.N + n0, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, d.N});\n"
            @"  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
            @"  matmul2d<desc, execution_simdgroups<4>> op; op.run(tA, tB, tC);\n"
            @"}", true, size_t(M)*K, size_t(N)*K, false);

        probe_format("FP4_E2M1 x FP4_E2M1 -> FP32",
            @"kernel void probe_k(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
            @"  int32_t m0 = tgid.y * 64, n0 = tgid.x * 64;\n"
            @"  tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline> tA(A + int64_t(m0)*(d.K/2), dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline> tB(B + int64_t(n0)*(d.K/2), dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K});\n"
            @"  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C + int64_t(m0)*d.N + n0, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, d.N});\n"
            @"  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
            @"  matmul2d<desc, execution_simdgroups<4>> op; op.run(tA, tB, tC);\n"
            @"}", true, size_t(M)*K/2, size_t(N)*K/2, false);

        probe_format("MXFP8 (FP8_E4M3 + UE8M0/32) -> FP32",
            @"kernel void probe_k(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]], device uchar* scA [[buffer(4)]], device uchar* scB [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
            @"  int32_t m0 = tgid.y * 64, n0 = tgid.x * 64;\n"
            @"  using ScaleTag = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;\n"
            @"  tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline, ScaleTag> tA(A + int64_t(m0)*d.K, dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K}, ScaleTag(scA + int64_t(m0)*(d.K/32)));\n"
            @"  tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline, ScaleTag> tB(B + int64_t(n0)*d.K, dextents<int32_t, 2>(d.K, 64), array<int32_t, 2>{1, d.K}, ScaleTag(scB + int64_t(n0)*(d.K/32)));\n"
            @"  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C + int64_t(m0)*d.N + n0, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, d.N});\n"
            @"  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
            @"  matmul2d<desc, execution_simdgroups<4>> op; op.run(tA, tB, tC);\n"
            @"}", true, size_t(M)*K, size_t(N)*K, true);

        std::printf("\n=== Smoke Probe Complete ===\n");
    }
    return 0;
}
