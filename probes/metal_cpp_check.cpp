// Compile-only verification of Homebrew metal-cpp (/opt/homebrew/include/metal_cpp) with C++23.
// Build:
//   clang++ -std=c++23 -O2 -I/opt/homebrew/include/metal_cpp -c probes/metal_cpp_check.cpp -o /tmp/metal_cpp_check.o
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

void verify_metal_cpp_mtl4_symbols(MTL::Device* dev) {
    auto* q = dev->newMTL4CommandQueue();
    auto* a = dev->newCommandAllocator();
    auto* cb = dev->newCommandBuffer();
    auto* cd = MTL4::CompilerDescriptor::alloc()->init();
    NS::Error* err = nullptr;
    auto* comp = dev->newCompiler(cd, &err);
    auto* ld = MTL4::LibraryDescriptor::alloc()->init();
    auto* opts = MTL::CompileOptions::alloc()->init();
    opts->setLanguageVersion(MTL::LanguageVersion4_0);
    opts->setMathMode(MTL::MathModeSafe);
    ld->setOptions(opts);
    auto* atd = MTL4::ArgumentTableDescriptor::alloc()->init();
    atd->setMaxBufferBindCount(8);
    auto* at = dev->newArgumentTable(atd, &err);
    auto* chd = MTL4::CounterHeapDescriptor::alloc()->init();
    chd->setType(MTL4::CounterHeapTypeTimestamp);
    chd->setCount(8);
    auto* ch = dev->newCounterHeap(chd, &err);
    auto* rsd = MTL::ResidencySetDescriptor::alloc()->init();
    auto* rs = dev->newResidencySet(rsd, &err);

    cb->beginCommandBuffer(a);
    auto* enc = cb->computeCommandEncoder();
    enc->setArgumentTable(at);
    enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->writeTimestamp(MTL4::TimestampGranularityRelaxed, ch, 0);
    enc->endEncoding();
    cb->endCommandBuffer();

    q->addResidencySet(rs);
    (void)comp;
    (void)ld;
    q->release();
    a->release();
    cb->release();
    cd->release();
    ld->release();
    opts->release();
    atd->release();
    at->release();
    chd->release();
    ch->release();
    rsd->release();
    rs->release();
}
