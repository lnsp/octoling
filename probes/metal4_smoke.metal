#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifdef SAFE_MATH_BUILD
#pragma STDC FP_CONTRACT OFF
#endif

// -----------------------------------------------------------------------------
// 1. Dual-build FP_CONTRACT / MathMode verification kernel
//    For a = 1 + 2^-23, b = 1 - 2^-23, c = -1:
//      - With FP_CONTRACT OFF + MTLMathModeSafe: fl(a*b)=1.0, 1.0 + (-1.0) == 0.0f
//      - With FMA contraction (Relaxed):         fma(a, b, c) == -2^-46 (~-1.4210855e-14f)
// -----------------------------------------------------------------------------
kernel void fma_contract_test(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    device float* out     [[buffer(3)]],
    uint gid              [[thread_position_in_grid]])
{
    float p = a[gid] * b[gid];
    out[gid] = p + c[gid];
}

// -----------------------------------------------------------------------------
// 2. Intra-encoder barrierAfterEncoderStages producer/consumer verification
// -----------------------------------------------------------------------------
kernel void barrier_producer(
    device uint* buf      [[buffer(0)]],
    constant uint& count  [[buffer(1)]],
    uint gid              [[thread_position_in_grid]])
{
    if (gid < count) {
        buf[gid] = gid * 7u + 13u;
    }
}

kernel void barrier_consumer(
    device const uint* src [[buffer(0)]],
    device uint* dst       [[buffer(1)]],
    constant uint& count   [[buffer(2)]],
    uint gid               [[thread_position_in_grid]])
{
    if (gid < count) {
        // Read a distant index written by another threadgroup to prove device-scope visibility
        uint rev = count - 1u - gid;
        dst[gid] = src[rev] ^ 0xA5A5A5A5u;
    }
}

// -----------------------------------------------------------------------------
// 3. Streaming DRAM bandwidth microbenchmark (copy uint4 x 4 per thread)
// -----------------------------------------------------------------------------
kernel void bw_copy_vec4(
    device const uint4* src [[buffer(0)]],
    device uint4* dst       [[buffer(1)]],
    constant uint& n_vec4   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]],
    uint grid_size          [[threads_per_grid]])
{
    for (uint i = gid; i < n_vec4; i += grid_size) {
        dst[i] = src[i];
    }
}

// -----------------------------------------------------------------------------
// 4. Metal 4 Neural Accelerator matmul2d kernels using pointer-offset tensor_inline
//    All use NT layout: A[M, K] row-major, B[N, K] row-major, C[M, N] row-major
//    C = A * B^T  (transpose_left=false, transpose_right=true)
//    Note Metal extents convention: extent(0) = innermost (stride 1) dimension.
// -----------------------------------------------------------------------------
struct GemmDims {
    int32_t M;
    int32_t N;
    int32_t K;
};

template <typename TA, typename TB, typename TC, int TILE_M, int TILE_N, int NSG>
inline void run_matmul2d_nt(
    device const TA* A,
    device const TB* B,
    device TC* C,
    constant GemmDims& d,
    uint2 tgid)
{
    const int32_t m0 = int32_t(tgid.y) * TILE_M;
    const int32_t n0 = int32_t(tgid.x) * TILE_N;
    if (m0 >= d.M || n0 >= d.N) return;

    const int32_t m_rem = min(TILE_M, d.M - m0);
    const int32_t n_rem = min(TILE_N, d.N - n0);

    // Zero-slice pointer-offset tensor_inline views
    // NOTE: Apple's MPPTensorOpsMatMul2dImpl.h does NOT strip `const` from element_type!
    // Must use non-const `device TA` (with const_cast if kernel buffer is device const).
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device TA*>(A) + int64_t(m0) * d.K,
        dextents<int32_t, 2>(d.K, m_rem),
        array<int32_t, 2>{1, d.K});

    tensor<device TB, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device TB*>(B) + int64_t(n0) * d.K,
        dextents<int32_t, 2>(d.K, n_rem),
        array<int32_t, 2>{1, d.K});

    tensor<device TC, dextents<int32_t, 2>, tensor_inline> tC(
        C + int64_t(m0) * d.N + n0,
        dextents<int32_t, 2>(n_rem, m_rem),
        array<int32_t, 2>{1, d.N});

    constexpr auto desc = matmul2d_descriptor(
        TILE_M,
        TILE_N,
        static_cast<int>(dynamic_extent),
        false, // transpose_left
        true,  // transpose_right (NT)
        false, // relaxed_precision
        matmul2d_descriptor::mode::multiply);

    matmul2d<desc, execution_simdgroups<NSG>> op;
    op.run(tA, tB, tC);
}

kernel void matmul2d_fp16_nt(
    device const half* A    [[buffer(0)]],
    device const half* B    [[buffer(1)]],
    device float* C         [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    run_matmul2d_nt<half, half, float, 64, 64, 4>(A, B, C, dims, tgid);
}

kernel void matmul2d_fp16_128x64_nt(
    device const half* A    [[buffer(0)]],
    device const half* B    [[buffer(1)]],
    device half* C          [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    run_matmul2d_nt<half, half, half, 128, 64, 4>(A, B, C, dims, tgid);
}

kernel void matmul2d_bf16_nt(
    device const bfloat* A  [[buffer(0)]],
    device const bfloat* B  [[buffer(1)]],
    device float* C         [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    run_matmul2d_nt<bfloat, bfloat, float, 64, 64, 4>(A, B, C, dims, tgid);
}

kernel void matmul2d_int8_nt(
    device const int8_t* A  [[buffer(0)]],
    device const int8_t* B  [[buffer(1)]],
    device int32_t* C       [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    run_matmul2d_nt<int8_t, int8_t, int32_t, 64, 64, 4>(A, B, C, dims, tgid);
}

kernel void matmul2d_int8_128x64_nt(
    device const int8_t* A  [[buffer(0)]],
    device const int8_t* B  [[buffer(1)]],
    device int32_t* C       [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    run_matmul2d_nt<int8_t, int8_t, int32_t, 128, 64, 4>(A, B, C, dims, tgid);
}

kernel void matmul2d_fp16_int8_nt(
    device const half* A    [[buffer(0)]],
    device const int8_t* B  [[buffer(1)]],
    device float* C         [[buffer(2)]],
    constant GemmDims& dims [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    run_matmul2d_nt<half, int8_t, float, 64, 64, 4>(A, B, C, dims, tgid);
}
