# Environment & Apple M5 Max Capabilities Ground Truth

> Verified directly against the live macOS 27.2.1 / Xcode 27.2 SDK headers, `sysctl`/`ioreg`, and compiled probes in `probes/` on the reference 128 GB M5 Max development host.

---

## 1. Hardware & OS Specifications

### Host & Operating System
| Property | Verified Value | Source |
| :--- | :--- | :--- |
| **OS** | `macOS 27.2.1` (Build `26B131`) | `sw_vers` |
| **Kernel** | `Darwin 27.2.0` (`xnu-13432.41.4~25/RELEASE_ARM64_T6050 arm64`) | `uname -a` |
| **Model ID** | `Mac17,7` | `sysctl hw.model` |
| **CPU Brand** | `Apple M5 Max` | `sysctl machdep.cpu.brand_string` |
| **CPU Cores** | **18 physical cores**: **6 Super** (`perflevel0`) + **12 Performance** (`perflevel1`), 0 E-cores | `sysctl hw.ncpu hw.perflevel*` |
| **CPU Caches** | L1I `128 KiB`, L1D `64 KiB`, Super L2 `16 MiB`, Perf L2 `8 MiB`, cacheline `128 B` | `sysctl hw.l1* hw.perflevel*.l2* hw.cachelinesize` |
| **Unified Memory** | **`137,438,953,472` bytes (`128.00 GiB`)**, VM page size **`16,384` B (`16 KiB`)** | `sysctl hw.memsize hw.pagesize` |
| **IOGPU Wired Limit** | `iogpu.wired_limit_mb = 0` (auto), `iogpu.dynamic_lwm = 1`, `debug.iogpu.metal4_disable_async_mapping = 0` | `sysctl iogpu.*` |

### Live Metal GPU Device Query (`Apple M5 Max`)
Verified directly from `MTLCreateSystemDefaultDevice()` in `probes/metal4_smoke.mm`:

| Property | Verified Value | Plan Impact |
| :--- | :--- | :--- |
| `device.name` | **`Apple M5 Max`** | Matches target lock |
| `device.architecture.name` | **`applegpu_g17s`** (IOKit class `AGXAcceleratorG17X`) | M5 Max (`T6050`) |
| `device.registryID` | `0x10000060c` | — |
| `device.hasUnifiedMemory` | `YES` | Zero-copy UMA |
| `device.recommendedMaxWorkingSetSize` | **`115,448,725,504` bytes (`107.52 GiB`)** | **+11.5 GiB larger** than the `~96 GB` assumed in the plan without touching `sysctl iogpu.wired_limit_mb`! |
| `device.maxBufferLength` | **`86,586,540,032` bytes (`80.64 GiB`)** | Single `MTLBuffer` easily fits all `20.2 GB` (or `40.6 GB` w/ INT8 mirror) arenas |
| `device.maxThreadgroupMemoryLength` | **`32,768` bytes (`32 KiB`)** | Matches plan's `32 KiB` TGEM budget |
| `device.maxThreadsPerThreadgroup` | `(1024, 1024, 1024)` | — |
| `supportsFamily:` | `Apple7`–**`Apple10`: YES**, **`Apple11`: NO**, `Metal3`: YES, **`Metal4`: YES** | M5 Max is `Apple10` + `Metal4` |
| `supportsDynamicLibraries` / `FunctionPointers` / `Raytracing` | `YES` / `YES` / `YES` | — |
| `queryTimestampFrequency` | **`24,000,000 Hz` (`24.000 MHz`, `41.667 ns/tick`)** | Exact divisor for `MTL4CounterHeap` timestamps |
| `sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp` | **`8` bytes** (`MTL4TimestampHeapEntry { uint64_t timestamp; }`) | — |
| `device.counterSets` (Metal 3) | `1` set: `timestamp` | — |
| `NSProcessInfo.processInfo.thermalState` | `0` (`NSProcessInfoThermalStateNominal`) | Available for thermal cruise |

---

## 2. Xcode, Clang, Metal Toolchain & `metal-cpp`

### Installed Toolchain Versions
| Tool | Version / Path | Notes |
| :--- | :--- | :--- |
| **Xcode** | `Xcode 27.2` (Build `27B52`) | — |
| **macOS SDK** | `27.2` at `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk` | Full Metal 4.0 + 4.1 (`macos(27.0)`) SDK |
| **Clang++** | `Apple clang version 21.0.0 (clang-2100.4.1.1)` (`arm64-apple-darwin27.2.0`) | `-std=c++23` verified working |
| **Offline `xcrun metal` / `metallib`** | **NOT INSTALLED** (`missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain`) | **CRITICAL — see workaround below** |
| **Runtime GPU Compiler** | OS `GPUCompiler.framework/Versions/32023` + `/System/Library/Frameworks/MetalPerformancePrimitives.framework` | **WORKS OUT OF THE BOX** via `MTL4Compiler` |
| **CMake** | `cmake 4.5.1` (`/opt/homebrew/bin/cmake`) | — |
| **Ninja** | **NOT installed** | Use `cmake -G "Unix Makefiles"` + `make -j18` (or install `ninja`) |
| **Git** | `git 2.56.1` (`/opt/homebrew/bin/git`), `git-lfs 3.8.1` | — |
| **LLVM / Rust** | `llvm 23.1.6`, `rust 1.100.0` (Homebrew) | Available for building `tokenizers` or LLVM tools |
| **`coremlc`** | `3600.25.1` (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlc`) | Invoke via `xcrun coremlc` (not on `$PATH`) |

### CRITICAL FINDING: Offline `xcrun metal` Missing vs. Runtime `MTL4Compiler` + `MTL4Archive`
In Xcode 26/27, Apple decoupled `MetalToolchain` (`metal`, `metallib`, `metal-tt`) from the base Xcode bundle. On this host, running `xcrun metal --version` (even outside sandbox) fails with:
```text
error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
```
**Engineering Solution (Zero-Dependency & Production-Ready):**
1. **Runtime Compilation Works Without `MetalToolchain`**: macOS 27.2 bundles the complete MSL 4.0/4.1 compiler and headers directly in `/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/lib/clang/32023/include/metal/` (`metal_tensor`, `metal_cooperative_tensor`, `metal_packed_numeric`) and `/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/`. Verified empirically in `probes/metal4_smoke.mm`: `MTL4Compiler newLibraryWithDescriptor:` compiles `.metal` sources containing `#include <metal_tensor>` and `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` directly on-device!
2. **Dual Safe vs. Relaxed Builds**: Create two `MTL4LibraryDescriptor` compilations with distinct `MTLCompileOptions`:
   - **Safe library** (`inkling_safe`): `mathMode = MTLMathModeSafe`, `mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise`, `languageVersion = MTLLanguageVersion4_0` (or `4_1`), plus `#pragma STDC FP_CONTRACT OFF` in the MSL source.
   - **GEMM library** (`inkling_gemm`): `mathMode = MTLMathModeRelaxed`, `mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast`, `languageVersion = MTLLanguageVersion4_0` (or `4_1`).
3. **Zero-Cold-Start Binary Caching Without `metallib`**: Attach an `MTL4PipelineDataSetSerializer` (`MTL4PipelineDataSetSerializerConfigurationCaptureBinaries`) to `MTL4CompilerDescriptor`, flush compiled GPU binaries to disk via `[serializer serializeAsArchiveAndFlushToURL:url error:&err]`, and reload instantaneously on subsequent launches via `[device newArchiveWithURL:url error:&err]` + `MTL4CompilerTaskOptions.lookupArchives`.
4. If prebuilt offline `.metallib` artifacts via `xcrun metal` / `xcrun metallib` are still desired for distribution, run `xcodebuild -downloadComponent MetalToolchain` once on the host.

### `metal-cpp` vs. Objective-C++ (`.mm`) Recommendation
- **`metal-cpp` IS installed locally** at `/opt/homebrew/include/metal_cpp/` (bundled by Homebrew `mlx 0.32.4`) and verified to compile cleanly with `clang++ -std=c++23` (`probes/metal_cpp_check.cpp`).
- **HOWEVER, Homebrew's `metal-cpp` is macOS 26.0 / Metal 4.0 level ONLY**:
  - Has 30 of 31 `MTL4*.hpp` headers (missing `MTL4BufferRange.hpp`).
  - **Missing ALL macOS 27.0 / Metal 4.1 APIs**: `MTLLanguageVersion4_1`, `MTLTensorPlaneType`, `MTLTensorDataTypeMetalFloat4E2M1`/`E4M3`/`E5M2`/`UE8M0`, `MTL4ComputePipelineDescriptor.optimizeForPersistentKernel`/`forwardProgressUsage`/`contentionRelief`, `MTLGPUFamilyApple11`.
- **Recommendation**: Use **Objective-C++ (`.mm`, `-std=c++23 -fobjc-arc`)** for the thin Metal 4 / CoreML / `IOSurface` HAL (`src/metal/`, `src/ane/`) and pure C++23 for all engine logic, scheduler, `.ink5` loader, tokenizer, and server. `.mm` compiles directly against the live macOS 27.2 SDK with zero header drift, full Metal 4.1 access, native `MTL4CommitFeedback` / `MTLSharedEvent` blocks, and direct `CoreML`/`IOSurface` interop.

---

## 3. Exact Verified Metal 4 SDK API Signatures & Plan Discrepancies

All signatures below are extracted verbatim from `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/`.

### Key API Differences From `inkling2_m5max_inference_plan.md`

| # | Area | Plan Assumption | Real macOS 27.2 Metal 4 SDK Requirement |
| :-: | :--- | :--- | :--- |
| **1** | **Encoder Timestamps** | `MTLCounterSampleBuffer` at encoder start/end | **`MTL4ComputeCommandEncoder` / `MTL4CommandBuffer` do NOT accept `MTLCounterSampleBuffer`** (that is Metal 3). Metal 4 uses **`MTL4CounterHeap`** (`MTL4CounterHeapTypeTimestamp`) via `[cmdBuf writeTimestampIntoHeap:heap atIndex:i]` or `[enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:heap atIndex:i]` (where `Relaxed` samples at encoder boundaries with minimal overhead), resolved via `[heap resolveCounterRange:]` (`MTL4TimestampHeapEntry`) and divided by `[device queryTimestampFrequency]` (`24 MHz`). Commit-level GPU timing is also available via `MTL4CommitOptions addFeedbackHandler:` (`GPUStartTime`/`GPUEndTime`). |
| **2** | **Resource Binding** | Implicit Metal 3 style or unspecified | `MTL4ComputeCommandEncoder` has **NO `setBuffer:offset:atIndex:`**. Bind GPU VAs (`buf.gpuAddress + offset`) into an **`MTL4ArgumentTable`** (`setAddress:atIndex:`, max 31 buffer slots) and attach once via `[enc setArgumentTable:argTable]`. Metal snapshots the table at each `dispatch*` call. |
| **3** | **`matmul2d` Pipeline Descriptor** | Standard pipeline descriptor | **`MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` is MANDATORY** for pipelines using `CooperativeTensor` / `matmul2d` (e.g., `MTLSizeMake(128, 1, 1)` for `execution_simdgroups<4>`). |
| **4** | **`matmul2d` `const` Element Bug (CRITICAL!)** | Standard `device const half*` tensor views | **Apple SDK Bug in `MPPTensorOpsMatMul2dImpl.h:6223–6231`**: `leftValueType` / `rightValueType` strip address-space and reference qualifiers, **NOT `const`**! Instantiating `tensor<device const half, ..., tensor_inline>` fails with `static_assert("Unsupported type")`. **Always use non-const `tensor<device T, ..., tensor_inline>`** (use `const_cast<device T*>` if kernel params are `device const T*`). |
| **5** | **`metal_tensor` Extents Ordering** | Row-major `(M, K)` intuition | `<metal_tensor>` uses **innermost-first (stride-1) extents**: `extent(0)` = contiguous columns, `extent(1)` = rows. For row-major NT GEMM (`C[M,N] = A[M,K] * B[N,K]^T` with `transpose_right=true`), construct pointer-offset `tensor_inline` with `tA(A + m0*K, dextents<int32_t,2>(K, m_rem), {1, K})`, `tB(B + n0*K, dextents<int32_t,2>(K, n_rem), {1, K})`, `tC(C + m0*N + n0, dextents<int32_t,2>(n_rem, m_rem), {1, N})` — zero `.slice()` calls! |
| **6** | **Offline `.metallib` vs Runtime** | `xcrun metal` + `xcrun metallib` | `MetalToolchain` is not installed on this machine. Use runtime `MTL4Compiler` + `MTL4PipelineDataSetSerializer`/`MTL4Archive` (or install `MetalToolchain`). |
| **7** | **Default GPU Wired Budget** | `~96 GB` default | Actually **`107.52 GiB`** (`recommendedMaxWorkingSetSize`) out of the box on macOS 27.2! |

### Exact Objective-C++ Signatures (Verified Compilable)

#### Device Factory Methods (`MTLDevice.h`)
```objc
id<MTL4CommandQueue>     q    = [device newMTL4CommandQueue];
id<MTL4CommandQueue>     q2   = [device newMTL4CommandQueueWithDescriptor:qDesc error:&err];
id<MTL4CommandAllocator> alloc= [device newCommandAllocator];
id<MTL4CommandBuffer>    cb   = [device newCommandBuffer];
id<MTL4ArgumentTable>    at   = [device newArgumentTableWithDescriptor:atDesc error:&err];
id<MTL4Compiler>         comp = [device newCompilerWithDescriptor:compDesc error:&err];
id<MTL4CounterHeap>      ch   = [device newCounterHeapWithDescriptor:chDesc error:&err];
id<MTL4Archive>          arch = [device newArchiveWithURL:url error:&err];
id<MTL4PipelineDataSetSerializer> ser = [device newPipelineDataSetSerializerWithDescriptor:serDesc];
id<MTLResidencySet>      rs   = [device newResidencySetWithDescriptor:rsDesc error:&err];
id<MTLSharedEvent>       ev   = [device newSharedEvent];
id<MTLIOCommandQueue>    ioq  = [device newIOCommandQueueWithDescriptor:ioDesc error:&err];
id<MTLIOFileHandle>      ioh  = [device newIOFileHandleWithURL:url error:&err];
id<MTLBuffer>            mmap = [device newBufferWithBytesNoCopy:ptr length:len options:opts deallocator:block];
uint64_t                 freq = [device queryTimestampFrequency];
NSUInteger               tsSz = [device sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp];
```

#### Compiler, Libraries & Compute Pipelines (`MTL4Compiler.h`, `MTL4LibraryDescriptor.h`, `MTL4ComputePipeline.h`, `MTLLibrary.h`)
```objc
MTLCompileOptions* opts = [MTLCompileOptions new];
opts.languageVersion = MTLLanguageVersion4_0; // or MTLLanguageVersion4_1 (macos 27.0+)
opts.mathMode = MTLMathModeSafe;              // MTLMathModeSafe=0, Relaxed=1, Fast=2
opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; // Fast=0, Precise=1
opts.preprocessorMacros = @{ @"SAFE_MATH_BUILD": @1 };

MTL4LibraryDescriptor* libDesc = [MTL4LibraryDescriptor new];
libDesc.name = @"inkling_safe";
libDesc.source = sourceNSString;
libDesc.options = opts;
id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:libDesc error:&err];

MTL4LibraryFunctionDescriptor* fnDesc = [MTL4LibraryFunctionDescriptor new];
fnDesc.library = lib;
fnDesc.name = @"my_kernel";

MTL4ComputePipelineDescriptor* pipeDesc = [MTL4ComputePipelineDescriptor new];
pipeDesc.label = @"my_kernel";
pipeDesc.computeFunctionDescriptor = fnDesc;
pipeDesc.requiredThreadsPerThreadgroup = MTLSizeMake(128, 1, 1); // REQUIRED for CooperativeTensor/matmul2d
// macOS 27.0+ optional hints:
// pipeDesc.optimizeForPersistentKernel = YES;
// pipeDesc.forwardProgressUsage = ...; pipeDesc.contentionRelief = ...;

id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pipeDesc
                                                              compilerTaskOptions:taskOpts
                                                                            error:&err];
```

#### Residency, Encoding, Barriers, Indirect Dispatch & Sync (`MTLResidencySet.h`, `MTL4CommandQueue.h`, `MTL4CommandBuffer.h`, `MTL4CommandEncoder.h`, `MTL4ComputeCommandEncoder.h`, `MTL4ArgumentTable.h`, `MTLEvent.h`)
```objc
// Permanent Residency Set (queue supports up to 32 residency sets)
MTLResidencySetDescriptor* rsDesc = [MTLResidencySetDescriptor new];
rsDesc.initialCapacity = count;
id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsDesc error:&err];
[rs addAllocations:allocArray count:n];
[rs commit];
[rs requestResidency];
[queue addResidencySet:rs];

// Encoding Loop (triple-buffer MTL4CommandAllocator; reset only after prior submit completes)
[alloc reset];
[cmdBuf beginCommandBufferWithAllocator:alloc];
[cmdBuf writeTimestampIntoHeap:counterHeap atIndex:0];

id<MTL4ComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
[enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:counterHeap atIndex:1];
[enc setArgumentTable:argTable]; // maxBufferBindCount <= 31, maxTextureBindCount <= 128

[argTable setAddress:bufA.gpuAddress + offset atIndex:0];
[enc setComputePipelineState:psoA];
[enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

// Mandatory Intra-Encoder RAW / Indirect-Dispatch Barrier:
[enc barrierAfterEncoderStages:MTLStageDispatch
           beforeEncoderStages:MTLStageDispatch
             visibilityOptions:MTL4VisibilityOptionDevice]; // MTL4VisibilityOptionNone=0, Device=1<<0, ResourceAlias=1<<1

// Indirect Dispatch (4-byte aligned MTLGPUAddress -> MTLDispatchThreadgroupsIndirectArguments):
[enc dispatchThreadgroupsWithIndirectBuffer:indirectBuf.gpuAddress + off
                      threadsPerThreadgroup:tg];

[enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:counterHeap atIndex:2];
[enc endEncoding];
[cmdBuf writeTimestampIntoHeap:counterHeap atIndex:3];
[cmdBuf endCommandBuffer];

// Queue Commit + Queue-Level SharedEvent Sync (legal between separate Target & Draft encoders!)
id<MTL4CommandBuffer> cbs[] = { cmdBuf };
[queue commit:cbs count:1 options:commitOpts]; // or [queue commit:cbs count:1]
[queue signalEvent:sharedEvent value:nextVal];
// Consumer queue or CPU wait:
// [queue waitForEvent:sharedEvent value:val];
// [sharedEvent waitUntilSignaledValue:nextVal timeoutMS:5000];
// [sharedEvent notifyListener:[MTLSharedEventListener sharedListener] atValue:nextVal block:...];
```

#### GPU-Direct NVMe I/O (`MTLIOCommandQueue.h`, `MTLIOCommandBuffer.h`)
```objc
MTLIOCommandQueueDescriptor* ioDesc = [MTLIOCommandQueueDescriptor new];
ioDesc.type = MTLIOCommandQueueTypeConcurrent;
ioDesc.priority = MTLIOPriorityHigh;
id<MTLIOCommandQueue> ioq = [device newIOCommandQueueWithDescriptor:ioDesc error:&err];
id<MTLIOFileHandle> fh = [device newIOFileHandleWithURL:fileURL error:&err];
id<MTLIOCommandBuffer> iocb = [ioq commandBuffer];
[iocb loadBuffer:dstBuf offset:dstOff size:bytes sourceHandle:fh sourceHandleOffset:fileOff];
[iocb signalEvent:sharedEvent value:v];
[iocb commit];
```

---

## 4. Metal Shading Language (MSL 4.0 / 4.1) & `MetalPerformancePrimitives`

### Exact Headers & Namespaces
- System MSL headers: `/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/lib/clang/32023/include/metal/`
  - `#include <metal_stdlib>`
  - `#include <metal_tensor>` (`metal::tensor`, `metal::tensor_inline`, `metal::tensor_handle`, `metal::tensor_offset`, `metal::extents`, `metal::dextents`, `metal::dynamic_extent`, `metal::execution_simdgroups<N>`, `metal::tensor_blockwise`)
  - `#include <metal_cooperative_tensor>` (`metal::cooperative_tensor`)
  - `#include <metal_packed_numeric>` (MSL 4.0: `int4b_format`, `uint4b_format`; MSL 4.1: `metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`, `metal_fp8_ue8m0_format`, `int2b_format`, `uint2b_format`, `metal::pack`, `metal::unpack`)
- MPP headers: `/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/` (and identical copy in macOS 27.2 SDK)
  - `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>`
  - `mpp::tensor_ops::matmul2d_descriptor(int m, int n, int k = dynamic_extent, bool transpose_left = false, bool transpose_right = false, bool relaxed_precision = false, mode matmul_mode = mode::multiply)`
  - `mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<N>>`

### Supported `matmul2d` Data Type Matrix (`MPPTensorOpsMatMul2d.h`)
- **MSL 4.0 (macOS 26.0+, confirmed M5 Max `Apple10`)**:
  - `half × half → {half, float}`, `bfloat × bfloat → {bfloat, float}`, `float × float → float`, mixed `half`/`bfloat`/`float`
  - `int8_t × int8_t → int32_t`, `uint8_t × uint8_t → int32_t`
  - Mixed `{half, bfloat, float} × {int8_t, uint8_t} → {half, bfloat, float}` (avoid due to NA throughput cliff)
  - `{half, bfloat} × {int4b_format, uint4b_format} → {half, bfloat, float}`, `{int8_t, uint8_t} × {int4b_format, uint4b_format} → int32_t`
- **MSL 4.1 Additions (macOS 27.0+, `__METAL_VERSION__ == 410`)**:
  - `int2b_format`, `uint2b_format`
  - `half × {metal_fp4_e2m1_format, metal_fp8_e4m3_format, metal_fp8_e5m2_format} → {half, float}`
  - `metal_fp4_e2m1_format × metal_fp4_e2m1_format → {half, float}`
  - `metal_fp8_e4m3_format × metal_fp8_e4m3_format → {half, float}`
  - `metal_fp8_e5m2_format × metal_fp8_e5m2_format → {half, float}`
  - Multi-plane blockwise scale tags (`__HAVE_TENSOR_MULTIPLANE__`): `tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>` (block size 32 along `extent(0)` with UE8M0 scales — OCP MXFP8/MXFP4!). Note: requires 32-element alignment on `extent(0)` and 128-byte stride alignment.
  - Also in MSL 4.1 (`metal_config` lines 1881–2117): `__HAVE_PERSISTENT__`, `__HAVE_ATOMIC_WAIT_NOTIFY__`, `__HAVE_CRITICAL_SECTION__`, `__HAVE_YIELD_SIMDGROUP__`, `__HAVE_PACKED_NUMERIC_TYPE_PACK_UNPACK__`.
  - *Note*: `Apple M5 Max` reports `supportsFamily(Apple10) = YES`, `Apple11 = NO`. Run `probes/metal4_smoke` Section 6 to verify whether FP8/FP4/MXFP8 `matmul2d` execute at native hardware speed or fall back on `Apple10`.

---

## 5. Smoke Probe Artifacts (`probes/`)

Three standalone files were created and compiled with zero warnings:

1. **`probes/metal4_smoke.metal`**:
   - `fma_contract_test` (with `#ifdef SAFE_MATH_BUILD` → `#pragma STDC FP_CONTRACT OFF` testing `(1 + 2^-23)*(1 - 2^-23) - 1 == 0.0f` vs `-2^-46`)
   - `barrier_producer` / `barrier_consumer` (262,144 cross-threadgroup reads testing `barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice`)
   - `bw_copy_vec4` (256 MiB streaming copy = 512 MB R+W DRAM bandwidth microbenchmark)
   - `matmul2d_fp16_nt` (`64×64` & `128×64`), `matmul2d_bf16_nt`, `matmul2d_int8_nt` (`64×64` & `128×64`), `matmul2d_fp16_int8_nt` using zero-slice pointer-offset non-const `tensor_inline`
2. **`probes/metal4_smoke.mm`** (compiled binary at `probes/metal4_smoke`):
   - Build command (verified exit 0, 0 warnings):
     ```bash
     clang++ -std=c++23 -O2 -fobjc-arc -framework Metal -framework Foundation \
       probes/metal4_smoke.mm -o probes/metal4_smoke
     ```
   - Tests: Device query, dual `MTL4Compiler` build (`MTLMathModeSafe` + `FP_CONTRACT OFF` vs `MTLMathModeRelaxed`), `MTL4PipelineDataSetSerializer` → `MTL4Archive` disk round-trip, `MTL4CommandQueue`/`Allocator`/`CommandBuffer`/`ComputeCommandEncoder`/`ArgumentTable`/`ResidencySet`/`CounterHeap`/`CommitFeedback`/`SharedEvent`, `MTLCounterSampleBuffer`, `MTLIOCommandQueue`, DRAM bandwidth (GB/s), `matmul2d` correctness + TFLOPS/TOPS (`M=N=K=4096`), and MSL 4.1 `INT4`/`FP4`/`FP8`/`MXFP8` hardware probe.
3. **`probes/metal_cpp_check.cpp`**:
   - Verified compile-clean (`clang++ -std=c++23 -O2 -I/opt/homebrew/include/metal_cpp -c probes/metal_cpp_check.cpp -o /tmp/metal_cpp_check.o`, exit 0) proving Homebrew's `metal-cpp` works for macOS 26.0 Metal 4.0 APIs.

### Live M5 Max GPU Verification & Microbenchmark Results
All three live GPU binaries executed cleanly on `Apple M5 Max` (`applegpu_g17s`, `macOS 27.2.1`, `thermalState = 0`):

- **`./probes/metal4_smoke` (PASS)**:
  - **Dual `MTL4Compiler` + `MTL4Archive`**: Safe (`MTL4.0`, `MTLMathModeSafe`, `FP_CONTRACT OFF`) -> `0.000000000e+00` (**PASS**); Relaxed (`MTL4.1`, `MTLMathModeRelaxed`) -> `-1.421085472e-14` (**PASS**); `MTL4PipelineDataSetSerializer` -> `MTL4Archive` reload (**OK**).
  - **Metal 4 Runtime Primitives**: `MTLCounterSampleBuffer` OK, `MTLIOCommandQueue loadBuffer` PASS (`status=3`), `MTLSharedEvent` wait PASS, `barrierAfterEncoderStages` (`262,144` cross-TG reads, `errors=0`) PASS, `MTL4CounterHeap` (`cmdBuf=26.33 us`, `enc=17.38 us`), `MTL4CommitFeedback` (`37.25 us`).
  - **Unified Memory Streaming Bandwidth (`256 MiB` copy = `512 MB` R+W)**: **`avg = 486.1 GB/s`, `peak = 541.8 GB/s`** (`88.2%` of 614 GB/s theoretical).
  - **Neural Accelerator `matmul2d` (`M=N=K=4096`)**:
    | Kernel | Steady-State Avg | Time (ms) | Verification |
    | :--- | :--- | :--- | :--- |
    | `FP16 × FP16 → FP32 (64×64)` | **`71.16 TFLOPS`** | `1.93 ms` | `maxErr = 0.000000` (PASS) |
    | `FP16 × FP16 → FP16 (128×64)` | **`64.56 TFLOPS`** (`peak 64.85`) | `2.13 ms` | — |
    | `INT8 × INT8 → INT32 (64×64)` | **`120.46 TOPS`** (`peak 120.56`) | `1.14 ms` | `maxErr = 0` (BIT-EXACT) |
    | `INT8 × INT8 → INT32 (128×64)` | **`123.29 TOPS`** (`peak 126.00`) | `1.11 ms` | — |
    | `BF16 × BF16 → FP32 (64×64)` | **`62.96 TFLOPS`** (`peak 63.14`) | `2.18 ms` | — |
    | `FP16 × INT8 → FP32 (64×64 mixed)` | **`69.97 TFLOPS`** | `1.96 ms` | Confirms `INT8×INT8` is `1.76×` faster |
  - **MSL 4.1 Packed Format Hardware Probe (`M=N=K=4096`)**: ALL 5 formats compiled and executed (`RUN OK!`): `INT8×INT4→INT32`, `FP16×FP4_E2M1→FP32` (`53.12 TFLOPS`), `FP8_E4M3×FP8_E4M3→FP32`, `FP4_E2M1×FP4_E2M1→FP32` (`56.70 TFLOPS`), and `MXFP8 (FP8_E4M3 + UE8M0/32)→FP32` (`47.27 TFLOPS`).
- **`./build/src/metal/test_metal4_hal` (ALL HAL TESTS PASSED)**:
  - Live `Apple M5 Max` (`applegpu_g17s`), Safe `0.000e+00` vs Relaxed `-1.421e-14`, `barrierAfterEncoderStages` + indirect dispatch bit-exact, `INT8×INT8` `matmul2d` bit-exact, `MTL4CounterHeap` (`0.021 ms`) + `MTL4CommitFeedback` (`0.021 ms`, `cb=1`), `TripleBufferedCommandRing` 6-iteration wrap-around, `MTLIOCommandQueue` byte-exact match vs `mmap`.
- **`./build/src/engine/test_target_graph` (ALL TARGET GRAPH & DSPARK TESTS PASSED)**:
  - End-to-end compilation of ALL 6 real `.metal` shader files (`shaders/{common,safe,attention,gemm}/*.metal`) via `PipelineRegistry::compile_from_directory()` with `allow_partial_shaders = false`: **`47/47` kernels compiled** (`safe = MSL 4.1`, `gemm = MSL 4.1`, `0` compile errors, `0` missing entry points, `0` `requiredThreadsPerThreadgroup` mismatches, `maxTGEM = 24,608 B <= 32 KiB` on `inkling_dspark_markov_rnn_step`).
  - Dual per-library `MTL4Archive` disk cache (`2 files`, `4,252,688 B`): **`cold = 104.8 ms` → `warm = 6.4 ms`** (`16.4×` speedup).

---

## 6. CoreML / ANE & Installed C++/Python Libraries

### CoreML / Apple Neural Engine Tooling
- **`coremlc`**: Installed at `/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlc` (`xcrun coremlc version` → **`3600.25.1`**).
- **SDK 27.2 `CoreML.framework` Verified APIs**:
  - `MLModelConfiguration.computeUnits = MLComputeUnitsCPUAndNeuralEngine` (pins ViT to ANE+CPU without touching GPU).
  - `MLNeuralEngineComputeDevice.totalCoreCount` (runtime ANE core count query).
  - Zero-copy `IOSurface` bridge: `[[MLMultiArray alloc] initWithPixelBuffer:pixelBuffer shape:...]` (backed by `kCVPixelBufferIOSurfacePropertiesKey`) + `[mtlDevice newTextureWithDescriptor:desc iosurface:surface plane:0]` or `newBufferWithBytesNoCopy:` on `IOSurfaceGetBaseAddress`.
- **`coremltools` (Python)**: **NOT installed** globally (install via `uv` when exporting the 4-bucket ViT `.mlpackage`).

### Python Environments & ML Packages
| Interpreter | Version | Installed ML Packages |
| :--- | :--- | :--- |
| `/opt/homebrew/bin/python3` (`python3.15`) | `3.15.2` | `mlx 0.32.4`, `numpy 2.5.5`, `cffi 2.1.1`, `pip 26.2.2` |
| `/opt/homebrew/bin/python3.14` | `3.14.10` | `numpy 2.5.5` |
| `~/.local/bin/python3.13` (`uv`) | `3.13.12` | stdlib only (base) |
| `~/.local/bin/python3.12` (`uv`) | `3.12.13` | stdlib only (base) |
| `/usr/bin/python3` | `3.9.6` | macOS system Python |
| **`uv`** | Installed at `/opt/homebrew/bin/uv` | Ready for isolated Python 3.12/3.13 venvs |

- **Missing globally (install via `uv` in project venvs if needed)**: `torch`, `mlx-lm`, `transformers`, `vllm`, `safetensors`, `tokenizers`, `xgrammar`, `coremltools`, `scipy`.

### Homebrew C++ & Systems Libraries (`/opt/homebrew/include`, `/opt/homebrew/lib`)
- **Installed & directly usable**:
  - `mlx 0.32.4` (includes `metal-cpp` at `/opt/homebrew/include/metal_cpp/`), `mlx-c 0.8.0`
  - **JSON**: `simdjson 5.2.0` (ultra-fast C++ JSON parser — already installed!), `json-c 0.19`
  - **HTTP/Networking**: `boost 1.92.0_1` (includes `Boost.Asio` + `Boost.Beast` HTTP/SSE server!), `llhttp 9.4.4`, `libnghttp2 1.71.0`, `libnghttp3 1.19.0`, `libevent 2.1.13_1`
  - **C++ Utilities**: `fmt 12.2.1`, `abseil 20260817.0`, `eigen 5.0.1`, `protobuf 36.2`, `hdrhistogram_c 0.12.1`, `jemalloc 5.4.0`
  - **Other**: `ollama 0.40.17`, `hf 2.4.0`
- **NOT installed in Homebrew**:
  - `nlohmann-json`, `cpp-httplib` (easy to vendor as single-header files or use installed `simdjson` + `Boost.Beast`/`llhttp`)
  - `xgrammar`, `tokenizers` (Rust `1.100.0` + `cmake 4.5.1` are installed to build `tokenizers-cpp` / `xgrammar` from source, or implement fast native BPE/tiktoken + grammar FSM in C++23)
  - `safetensors` (trivial ~100-line C++23 header-parser + `mmap` directly using `simdjson`!)
  - `ninja`
