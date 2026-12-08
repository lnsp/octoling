#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "octoling/ane_vit.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sys/mman.h>
#include <utility>

namespace octoling {

namespace {

inline NSString* to_nsstring(std::string_view sv) {
    if (sv.empty()) return @"";
    return [[NSString alloc] initWithBytes:sv.data()
                                    length:sv.size()
                                  encoding:NSUTF8StringEncoding];
}

inline std::string format_nserror(NSError* err, std::string_view fallback) {
    if (!err) return std::string(fallback);
    const char* utf8 = err.localizedDescription.UTF8String;
    return (utf8 && *utf8) ? std::string(utf8) : std::string(fallback);
}

// Local self-contained FP16/BF16 helpers so octoling_ane has no dependency on octoling_kv_radix
inline uint16_t vit_fp32_to_fp16(float x) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t exp = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7BFFu); // Clamp to finite max 65504
    if (unbiased < -24) return static_cast<uint16_t>(sign);
    if (unbiased < -14) {
        const uint32_t full = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
        const uint32_t rb = 1u << (shift - 1u);
        uint32_t hm = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (hm & 1u) != 0)) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    const uint32_t he = static_cast<uint32_t>(unbiased + 15);
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0)) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            if (he + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | ((he + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (he << 10) | hm);
}

inline float vit_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0) { m <<= 1; --e; }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant ? ((mant << 13) | 0x400000u) : 0u));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float vit_bf16_to_fp32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t vit_fp32_to_bf16(float x) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

inline float gelu_exact(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

inline void layernorm_row(
    const float* x,
    const uint16_t* weight_bf16,
    const uint16_t* bias_bf16,
    float* out,
    uint32_t dim,
    float eps) noexcept
{
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; ++i) sum += x[i];
    const double mean = sum / static_cast<double>(dim);
    double var_sum = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double d = static_cast<double>(x[i]) - mean;
        var_sum += d * d;
    }
    const float inv_std = static_cast<float>(1.0 / std::sqrt(var_sum / static_cast<double>(dim) + eps));
    const float fmean = static_cast<float>(mean);
    for (uint32_t i = 0; i < dim; ++i) {
        const float w = vit_bf16_to_fp32(weight_bf16[i]);
        const float b = vit_bf16_to_fp32(bias_bf16[i]);
        out[i] = (x[i] - fmean) * inv_std * w + b;
    }
}

inline void linear_bf16(
    const float* x,           // [M, K]
    const uint16_t* w_bf16,   // [N, K] row-major
    const uint16_t* b_bf16,   // [N] or nullptr
    float* y,                 // [M, N]
    uint32_t M,
    uint32_t N,
    uint32_t K) noexcept
{
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x + size_t(m) * K;
        float* yr = y + size_t(m) * N;
        for (uint32_t n = 0; n < N; ++n) {
            const uint16_t* wr = w_bf16 + size_t(n) * K;
            float acc = b_bf16 ? vit_bf16_to_fp32(b_bf16[n]) : 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += xr[k] * vit_bf16_to_fp32(wr[k]);
            }
            yr[n] = acc;
        }
    }
}

uint32_t round_to_even_min2(double v) noexcept {
    long r = std::lround(v / 2.0) * 2L;
    if (r < 2L) r = 2L;
    return static_cast<uint32_t>(r);
}

// Helper to create an IOSurface-backed FP16 MLMultiArray from packed FP16 rows
Result<MLMultiArray*> make_iosurface_mlarray(
    uint32_t rows,
    uint32_t cols,
    NSArray<NSNumber*>* shape,
    std::span<const uint16_t> packed_fp16,
    CVPixelBufferRef* out_pb_retained)
{
    if (packed_fp16.size() < size_t(rows) * cols) {
        return make_error(ErrorCode::InvalidArgument, "Input FP16 buffer smaller than shape");
    }
    CVPixelBufferRef pb = nullptr;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    CVReturn cvr = CVPixelBufferCreate(
        kCFAllocatorDefault, cols, rows,
        kCVPixelFormatType_OneComponent16Half,
        (__bridge CFDictionaryRef)attrs, &pb);
    if (cvr != kCVReturnSuccess || !pb) {
        // Fallback to standard FP16 MLMultiArray if IOSurfaceRoot is unavailable (e.g. sandbox)
        NSError* err = nil;
        MLMultiArray* arr = [[MLMultiArray alloc] initWithShape:shape
                                                       dataType:MLMultiArrayDataTypeFloat16
                                                          error:&err];
        if (!arr) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "CVPixelBufferCreate and MLMultiArray fallback failed"));
        }
        const uint16_t* src_ptr = packed_fp16.data();
        const size_t copy_bytes = size_t(rows) * size_t(cols) * sizeof(uint16_t);
        [arr getMutableBytesWithHandler:^(void* mutableBytes, NSInteger size, NSArray<NSNumber*>* /*strides*/) {
            std::memcpy(mutableBytes, src_ptr, std::min(static_cast<size_t>(size), copy_bytes));
        }];
        if (out_pb_retained) *out_pb_retained = nullptr;
        return arr;
    }

    CVPixelBufferLockBaseAddress(pb, 0);
    auto* base = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pb));
    const size_t bpr = CVPixelBufferGetBytesPerRow(pb);
    const size_t row_bytes = size_t(cols) * sizeof(uint16_t);
    for (uint32_t r = 0; r < rows; ++r) {
        std::memcpy(base + size_t(r) * bpr, packed_fp16.data() + size_t(r) * cols, row_bytes);
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);

    MLMultiArray* arr = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
    if (!arr) {
        CVPixelBufferRelease(pb);
        return make_error(ErrorCode::RuntimeError, "MLMultiArray initWithPixelBuffer failed");
    }
    if (out_pb_retained) {
        *out_pb_retained = pb;
    } else {
        CVPixelBufferRelease(pb);
    }
    return arr;
}

} // namespace

// =============================================================================
// Image Patchification & 2D Positional Embedding Interpolation (Pure C++23)
// =============================================================================

Result<PatchifiedImage> patchify_image(
    const ImageInput& image,
    std::span<const float> pos_embed_table_fp32)
{
    if (image.width == 0 || image.height == 0) {
        return make_error(ErrorCode::InvalidArgument, "Image width and height must be > 0");
    }
    if (image.channels != 3u && image.channels != 4u) {
        return make_error(ErrorCode::InvalidArgument, "Image channels must be 3 (RGB) or 4 (RGBA)");
    }
    const size_t expected_bytes = size_t(image.width) * size_t(image.height) * size_t(image.channels);
    if (image.pixels.size() != expected_bytes) {
        return make_error(ErrorCode::InvalidArgument, "Image pixel buffer size does not match W*H*C");
    }
    const size_t expected_posemb_elems = size_t(kVitPosEmbGrid) * size_t(kVitPosEmbGrid) * size_t(kVitHiddenDim);
    if (!pos_embed_table_fp32.empty() && pos_embed_table_fp32.size() != expected_posemb_elems) {
        return make_error(ErrorCode::InvalidArgument,
                          "pos_embed_table_fp32 must be empty or have 32*32*1024 elements");
    }

    // Compute aspect-preserving even patch grid (each merged 2x2 block = 40x40 px), capped at 4096 patches
    uint32_t grid_h = round_to_even_min2(static_cast<double>(image.height) / static_cast<double>(kVitPatchSize));
    uint32_t grid_w = round_to_even_min2(static_cast<double>(image.width) / static_cast<double>(kVitPatchSize));

    constexpr uint32_t kMaxPatches = static_cast<uint32_t>(VitBucket::P4096);
    if (uint64_t(grid_h) * uint64_t(grid_w) > kMaxPatches) {
        const double scale = std::sqrt(static_cast<double>(kMaxPatches) /
                                       (static_cast<double>(grid_h) * static_cast<double>(grid_w)));
        grid_h = round_to_even_min2(static_cast<double>(grid_h) * scale);
        grid_w = round_to_even_min2(static_cast<double>(grid_w) * scale);
        while (uint64_t(grid_h) * uint64_t(grid_w) > kMaxPatches) {
            if (grid_h >= grid_w && grid_h > 2u) {
                grid_h -= 2u;
            } else if (grid_w > 2u) {
                grid_w -= 2u;
            } else {
                break;
            }
        }
    }

    const uint32_t resized_h = grid_h * kVitPatchSize;
    const uint32_t resized_w = grid_w * kVitPatchSize;
    const uint32_t valid_patches = grid_h * grid_w;
    const VitBucket bucket = select_vit_bucket(valid_patches);
    const uint32_t bucket_patches = static_cast<uint32_t>(bucket);

    // Bilinear resize + normalize into float RGB [resized_h, resized_w, 3]
    // processor_config.json: rescale 1/255, mean=0.5, std=0.5 -> px / 127.5 - 1.0
    std::vector<float> rgb_norm(size_t(resized_h) * size_t(resized_w) * 3u);
    const bool exact_dims = (resized_h == image.height && resized_w == image.width);

    if (exact_dims) {
        const uint8_t* src = image.pixels.data();
        const uint32_t ch = image.channels;
        for (size_t i = 0, n = size_t(resized_h) * size_t(resized_w); i < n; ++i) {
            rgb_norm[i * 3 + 0] = static_cast<float>(src[i * ch + 0]) * (1.0f / 127.5f) - 1.0f;
            rgb_norm[i * 3 + 1] = static_cast<float>(src[i * ch + 1]) * (1.0f / 127.5f) - 1.0f;
            rgb_norm[i * 3 + 2] = static_cast<float>(src[i * ch + 2]) * (1.0f / 127.5f) - 1.0f;
        }
    } else {
        const double scale_y = static_cast<double>(image.height) / static_cast<double>(resized_h);
        const double scale_x = static_cast<double>(image.width) / static_cast<double>(resized_w);
        const uint32_t ch = image.channels;
        for (uint32_t y = 0; y < resized_h; ++y) {
            const double sy = std::clamp((static_cast<double>(y) + 0.5) * scale_y - 0.5,
                                         0.0, static_cast<double>(image.height - 1u));
            const uint32_t y0 = static_cast<uint32_t>(std::floor(sy));
            const uint32_t y1 = std::min(y0 + 1u, image.height - 1u);
            const float wy = static_cast<float>(sy - static_cast<double>(y0));
            const float wy0 = 1.0f - wy;

            for (uint32_t x = 0; x < resized_w; ++x) {
                const double sx = std::clamp((static_cast<double>(x) + 0.5) * scale_x - 0.5,
                                             0.0, static_cast<double>(image.width - 1u));
                const uint32_t x0 = static_cast<uint32_t>(std::floor(sx));
                const uint32_t x1 = std::min(x0 + 1u, image.width - 1u);
                const float wx = static_cast<float>(sx - static_cast<double>(x0));
                const float wx0 = 1.0f - wx;

                const size_t i00 = (size_t(y0) * image.width + x0) * ch;
                const size_t i01 = (size_t(y0) * image.width + x1) * ch;
                const size_t i10 = (size_t(y1) * image.width + x0) * ch;
                const size_t i11 = (size_t(y1) * image.width + x1) * ch;
                const size_t dst = (size_t(y) * resized_w + x) * 3u;

                for (uint32_t c = 0; c < 3u; ++c) {
                    const float top = wy0 * (wx0 * image.pixels[i00 + c] + wx * image.pixels[i01 + c]);
                    const float bot = wy  * (wx0 * image.pixels[i10 + c] + wx * image.pixels[i11 + c]);
                    rgb_norm[dst + c] = (top + bot) * (1.0f / 127.5f) - 1.0f;
                }
            }
        }
    }

    PatchifiedImage out;
    out.orig_width = image.width;
    out.orig_height = image.height;
    out.resized_width = resized_w;
    out.resized_height = resized_h;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.valid_patches = valid_patches;
    out.valid_merged_tokens = valid_patches / (kVitMergeSize * kVitMergeSize);
    out.bucket = bucket;

    out.patches_fp16.assign(size_t(bucket_patches) * kVitPatchDim, 0u);
    out.pos_embed_fp16.assign(size_t(bucket_patches) * kVitHiddenDim, 0u);
    out.attn_mask_fp16.assign(size_t(bucket_patches) + 1u, 0u); // CLS (idx 0) + valid = 0.0

    // Mask padded patch tokens with finite FP16 minimum (-65504.0 = 0xFBFF) so ANE softmax has zero NaNs
    const uint16_t neg_mask = vit_fp32_to_fp16(-65504.0f);
    for (uint32_t p = valid_patches; p < bucket_patches; ++p) {
        out.attn_mask_fp16[size_t(p) + 1u] = neg_mask;
    }

    // Extract 20x20 RGB patches and bilinearly interpolated 2D pos_embed in 2x2 merge-block order
    const uint32_t merge_h = grid_h / kVitMergeSize;
    const uint32_t merge_w = grid_w / kVitMergeSize;

    for (uint32_t by = 0; by < merge_h; ++by) {
        for (uint32_t bx = 0; bx < merge_w; ++bx) {
            const uint32_t block_idx = by * merge_w + bx;
            for (uint32_t dy = 0; dy < kVitMergeSize; ++dy) {
                for (uint32_t dx = 0; dx < kVitMergeSize; ++dx) {
                    const uint32_t patch_idx = block_idx * 4u + dy * 2u + dx;
                    const uint32_t py = by * 2u + dy;
                    const uint32_t px = bx * 2u + dx;

                    // Patch tensor layout: [C=3, ph=20, pw=20] flattened to 1200 FP16
                    uint16_t* pdst = out.patches_fp16.data() + size_t(patch_idx) * kVitPatchDim;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        for (uint32_t r = 0; r < kVitPatchSize; ++r) {
                            const uint32_t img_y = py * kVitPatchSize + r;
                            for (uint32_t col = 0; col < kVitPatchSize; ++col) {
                                const uint32_t img_x = px * kVitPatchSize + col;
                                const float val = rgb_norm[(size_t(img_y) * resized_w + img_x) * 3u + c];
                                pdst[(c * kVitPatchSize + r) * kVitPatchSize + col] = vit_fp32_to_fp16(val);
                            }
                        }
                    }

                    // 2D bilinear interpolation from [32, 32, 1024] position_embedding table
                    if (!pos_embed_table_fp32.empty()) {
                        const double gy = (grid_h > 1u)
                                              ? (static_cast<double>(py) * (kVitPosEmbGrid - 1u) / (grid_h - 1u))
                                              : 0.0;
                        const double gx = (grid_w > 1u)
                                              ? (static_cast<double>(px) * (kVitPosEmbGrid - 1u) / (grid_w - 1u))
                                              : 0.0;
                        const uint32_t gy0 = static_cast<uint32_t>(std::floor(gy));
                        const uint32_t gx0 = static_cast<uint32_t>(std::floor(gx));
                        const uint32_t gy1 = std::min(gy0 + 1u, kVitPosEmbGrid - 1u);
                        const uint32_t gx1 = std::min(gx0 + 1u, kVitPosEmbGrid - 1u);
                        const float wy = static_cast<float>(gy - gy0);
                        const float wx = static_cast<float>(gx - gx0);
                        const float w00 = (1.0f - wy) * (1.0f - wx);
                        const float w01 = (1.0f - wy) * wx;
                        const float w10 = wy * (1.0f - wx);
                        const float w11 = wy * wx;

                        const float* p00 = pos_embed_table_fp32.data() + (size_t(gy0) * kVitPosEmbGrid + gx0) * kVitHiddenDim;
                        const float* p01 = pos_embed_table_fp32.data() + (size_t(gy0) * kVitPosEmbGrid + gx1) * kVitHiddenDim;
                        const float* p10 = pos_embed_table_fp32.data() + (size_t(gy1) * kVitPosEmbGrid + gx0) * kVitHiddenDim;
                        const float* p11 = pos_embed_table_fp32.data() + (size_t(gy1) * kVitPosEmbGrid + gx1) * kVitHiddenDim;
                        uint16_t* edst = out.pos_embed_fp16.data() + size_t(patch_idx) * kVitHiddenDim;
                        for (uint32_t d = 0; d < kVitHiddenDim; ++d) {
                            const float v = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                            edst[d] = vit_fp32_to_fp16(v);
                        }
                    }
                }
            }
        }
    }

    return out;
}

// =============================================================================
// ZeroCopyIOSurfaceBuffer (CVPixelBuffer + IOSurface -> MetalBuffer NoCopy)
// =============================================================================

struct ZeroCopyIOSurfaceBuffer::Impl {
    CVPixelBufferRef pixel_buffer = nullptr;
    IOSurfaceRef     surface      = nullptr; // Owned by pixel_buffer when IOSurface-backed
    void*            host_fallback = nullptr; // Used only if CVPixelBufferCreate is sandbox-blocked
    uint32_t         rows         = 0;
    uint32_t         cols         = 0;
    size_t           bytes_per_row = 0;
    size_t           alloc_bytes  = 0;
    MetalBuffer      metal_buf;
    bool             used_zero_copy_bridge = false;

    ~Impl() {
        metal_buf = MetalBuffer{}; // Release MetalBuffer before pixel_buffer / host_fallback
        if (pixel_buffer) {
            CVPixelBufferRelease(pixel_buffer);
            pixel_buffer = nullptr;
        }
        if (host_fallback && alloc_bytes > 0) {
            ::munmap(host_fallback, alloc_bytes);
            host_fallback = nullptr;
        }
    }
};

ZeroCopyIOSurfaceBuffer::ZeroCopyIOSurfaceBuffer() noexcept = default;
ZeroCopyIOSurfaceBuffer::ZeroCopyIOSurfaceBuffer(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
ZeroCopyIOSurfaceBuffer::~ZeroCopyIOSurfaceBuffer() = default;
ZeroCopyIOSurfaceBuffer::ZeroCopyIOSurfaceBuffer(ZeroCopyIOSurfaceBuffer&&) noexcept = default;
ZeroCopyIOSurfaceBuffer& ZeroCopyIOSurfaceBuffer::operator=(ZeroCopyIOSurfaceBuffer&&) noexcept = default;

Result<ZeroCopyIOSurfaceBuffer> ZeroCopyIOSurfaceBuffer::create_fp16(
    uint32_t rows,
    uint32_t cols,
    Metal4Device* device,
    std::string_view label)
{
    if (rows == 0 || cols == 0) {
        return make_error(ErrorCode::InvalidArgument, "IOSurface dimensions must be > 0");
    }
    @autoreleasepool {
        CVPixelBufferRef pb = nullptr;
        NSDictionary* attrs = @{
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
        };
        CVReturn cvr = CVPixelBufferCreate(
            kCFAllocatorDefault, cols, rows,
            kCVPixelFormatType_OneComponent16Half,
            (__bridge CFDictionaryRef)attrs, &pb);

        auto impl = std::make_unique<Impl>();
        impl->rows = rows;
        impl->cols = cols;

        if (cvr == kCVReturnSuccess && pb != nullptr) {
            IOSurfaceRef surf = CVPixelBufferGetIOSurface(pb);
            impl->pixel_buffer = pb;
            impl->surface = surf;
            if (surf != nullptr) {
                impl->bytes_per_row = IOSurfaceGetBytesPerRow(surf);
                impl->alloc_bytes = IOSurfaceGetAllocSize(surf);
            } else {
                impl->bytes_per_row = CVPixelBufferGetBytesPerRow(pb);
                impl->alloc_bytes = impl->bytes_per_row * rows;
            }
        } else {
            // Inside Seatbelt sandbox, IOSurfaceRoot IOKit is blocked (kCVReturnAllocationFailed = -6662).
            // Fall back cleanly to a host-RAM CVPixelBuffer (no IOSurface), or 16 KiB-aligned mmap buffer.
            pb = nullptr;
            cvr = CVPixelBufferCreate(
                kCFAllocatorDefault, cols, rows,
                kCVPixelFormatType_OneComponent16Half,
                nullptr, &pb);
            if (cvr == kCVReturnSuccess && pb != nullptr) {
                impl->pixel_buffer = pb;
                impl->surface = nullptr;
                impl->bytes_per_row = CVPixelBufferGetBytesPerRow(pb);
                impl->alloc_bytes = impl->bytes_per_row * rows;
            } else {
                const size_t bpr = align_up(size_t(cols) * sizeof(uint16_t), kCachelineSize);
                const size_t total = align_up(bpr * size_t(rows), kPageSize);
                void* ptr = ::mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANON, -1, 0);
                if (ptr == MAP_FAILED) {
                    return make_error(ErrorCode::OutOfMemory,
                                      "Both CVPixelBufferCreate and fallback mmap failed");
                }
                impl->host_fallback = ptr;
                impl->bytes_per_row = bpr;
                impl->alloc_bytes = total;
            }
        }

        // Zero-copy IOSurface -> MetalBuffer bridge when Metal 4 device & IOSurface are active
        if (device != nullptr && device->valid()) {
            const size_t packed_row_bytes = size_t(cols) * sizeof(uint16_t);
            const bool packed_stride = (impl->bytes_per_row == packed_row_bytes);
            if (packed_stride && impl->surface != nullptr && impl->pixel_buffer != nullptr) {
                void* base = nullptr;
                if (IOSurfaceLock(impl->surface, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
                    base = IOSurfaceGetBaseAddress(impl->surface);
                    IOSurfaceUnlock(impl->surface, kIOSurfaceLockReadOnly, nullptr);
                }
                const size_t min_bytes = size_t(rows) * packed_row_bytes;
                if (base != nullptr &&
                    is_aligned(reinterpret_cast<uintptr_t>(base), kPageSize) &&
                    impl->alloc_bytes >= min_bytes &&
                    is_aligned(impl->alloc_bytes, kPageSize) &&
                    impl->alloc_bytes >= kPageSize) {
                    CVPixelBufferRef pb_retain = impl->pixel_buffer;
                    CVPixelBufferRetain(pb_retain);
                    auto mb_res = device->wrap_external_memory_nocopy(
                        base, impl->alloc_bytes,
                        [pb_retain](void*, size_t) { CVPixelBufferRelease(pb_retain); },
                        /*untracked=*/true,
                        label.empty() ? std::string_view("ane_iosurface_nocopy") : label);
                    if (mb_res) {
                        impl->metal_buf = std::move(*mb_res);
                        impl->used_zero_copy_bridge = true;
                    } else {
                        CVPixelBufferRelease(pb_retain);
                    }
                }
            }
            if (!impl->metal_buf.valid()) {
                // Fallback Metal shared buffer if IOSurface was unavailable, row-padded, or unaligned
                auto mb_res = device->alloc_buffer(
                    align_up(size_t(rows) * packed_row_bytes, kPageSize),
                    BufferStorageMode::Shared, /*untracked=*/true,
                    label.empty() ? std::string_view("ane_vit_metal_staging") : label);
                if (mb_res) {
                    impl->metal_buf = std::move(*mb_res);
                    impl->used_zero_copy_bridge = false;
                }
            }
        }

        return ZeroCopyIOSurfaceBuffer(std::move(impl));
    }
}

bool ZeroCopyIOSurfaceBuffer::valid() const noexcept {
    return impl_ && (impl_->pixel_buffer != nullptr || impl_->host_fallback != nullptr);
}
uint32_t ZeroCopyIOSurfaceBuffer::rows() const noexcept { return valid() ? impl_->rows : 0u; }
uint32_t ZeroCopyIOSurfaceBuffer::cols() const noexcept { return valid() ? impl_->cols : 0u; }
size_t ZeroCopyIOSurfaceBuffer::bytes_per_row() const noexcept { return valid() ? impl_->bytes_per_row : 0u; }
size_t ZeroCopyIOSurfaceBuffer::alloc_bytes() const noexcept { return valid() ? impl_->alloc_bytes : 0u; }
bool ZeroCopyIOSurfaceBuffer::is_iosurface_backed() const noexcept { return valid() && impl_->surface != nullptr; }
bool ZeroCopyIOSurfaceBuffer::has_metal_bridge() const noexcept { return valid() && impl_->metal_buf.valid(); }
bool ZeroCopyIOSurfaceBuffer::used_zero_copy_metal_bridge() const noexcept {
    return valid() && impl_->used_zero_copy_bridge;
}
const MetalBuffer& ZeroCopyIOSurfaceBuffer::metal_buffer() const noexcept {
    static const MetalBuffer kEmpty{};
    return valid() ? impl_->metal_buf : kEmpty;
}

Status ZeroCopyIOSurfaceBuffer::write_fp16_rows(std::span<const uint16_t> src_packed_rows) {
    if (!valid()) return make_error(ErrorCode::InvalidArgument, "ZeroCopyIOSurfaceBuffer is invalid");
    const size_t max_elems = size_t(impl_->rows) * size_t(impl_->cols);
    if (src_packed_rows.size() > max_elems || (src_packed_rows.size() % impl_->cols) != 0) {
        return make_error(ErrorCode::InvalidArgument, "src_packed_rows size must be a valid multiple of cols");
    }
    const uint32_t n_rows = static_cast<uint32_t>(src_packed_rows.size() / impl_->cols);
    const size_t row_bytes = size_t(impl_->cols) * sizeof(uint16_t);

    if (impl_->pixel_buffer != nullptr) {
        CVPixelBufferLockBaseAddress(impl_->pixel_buffer, 0);
        auto* base = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(impl_->pixel_buffer));
        for (uint32_t r = 0; r < n_rows; ++r) {
            std::memcpy(base + size_t(r) * impl_->bytes_per_row,
                        src_packed_rows.data() + size_t(r) * impl_->cols,
                        row_bytes);
        }
        CVPixelBufferUnlockBaseAddress(impl_->pixel_buffer, 0);
    } else {
        auto* base = static_cast<uint8_t*>(impl_->host_fallback);
        for (uint32_t r = 0; r < n_rows; ++r) {
            std::memcpy(base + size_t(r) * impl_->bytes_per_row,
                        src_packed_rows.data() + size_t(r) * impl_->cols,
                        row_bytes);
        }
    }

    // If MetalBuffer is a non-zero-copy fallback staging buffer, mirror rows into it
    if (impl_->metal_buf.valid() && !impl_->used_zero_copy_bridge && impl_->metal_buf.contents() != nullptr) {
        std::memcpy(impl_->metal_buf.contents(), src_packed_rows.data(), src_packed_rows.size() * sizeof(uint16_t));
    }
    return {};
}

Result<std::vector<uint16_t>> ZeroCopyIOSurfaceBuffer::read_fp16_rows(uint32_t num_rows) const {
    if (!valid()) return make_error(ErrorCode::InvalidArgument, "ZeroCopyIOSurfaceBuffer is invalid");
    if (num_rows > impl_->rows) {
        return make_error(ErrorCode::InvalidArgument, "num_rows exceeds IOSurface height");
    }
    std::vector<uint16_t> out(size_t(num_rows) * size_t(impl_->cols));
    const size_t row_bytes = size_t(impl_->cols) * sizeof(uint16_t);

    if (impl_->pixel_buffer != nullptr) {
        CVPixelBufferLockBaseAddress(impl_->pixel_buffer, kCVPixelBufferLock_ReadOnly);
        const auto* base = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(impl_->pixel_buffer));
        for (uint32_t r = 0; r < num_rows; ++r) {
            std::memcpy(out.data() + size_t(r) * impl_->cols,
                        base + size_t(r) * impl_->bytes_per_row,
                        row_bytes);
        }
        CVPixelBufferUnlockBaseAddress(impl_->pixel_buffer, kCVPixelBufferLock_ReadOnly);
    } else {
        const auto* base = static_cast<const uint8_t*>(impl_->host_fallback);
        for (uint32_t r = 0; r < num_rows; ++r) {
            std::memcpy(out.data() + size_t(r) * impl_->cols,
                        base + size_t(r) * impl_->bytes_per_row,
                        row_bytes);
        }
    }
    return out;
}

// =============================================================================
// AneVit Runtime Implementation
// =============================================================================

struct AneVit::Impl {
    AneVitConfig       cfg;
    Metal4Device*      device = nullptr;
    Arena2WeightsView  arena2_weights{};
    bool               has_arena2 = false;
    std::vector<float> pos_embed_table_fp32; // [32 * 32 * 1024] if loaded

    AneHardwareInfo hw_info{};
    // 4 static-shape CoreML models pinned to MLComputeUnitsCPUAndNeuralEngine
    MLModel* bucket_models[4] = {nil, nil, nil, nil};
};

AneVit::AneVit(std::shared_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
AneVit::~AneVit() = default;
AneVit::AneVit(AneVit&&) noexcept = default;
AneVit& AneVit::operator=(AneVit&&) noexcept = default;

AneHardwareInfo AneVit::query_ane_hardware() {
    AneHardwareInfo info;
    @autoreleasepool {
        if (@available(macOS 14.0, *)) {
            NSArray<id<MLComputeDeviceProtocol>>* devices = MLAllComputeDevices();
            for (id<MLComputeDeviceProtocol> dev in devices) {
                if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                    auto* ne = static_cast<MLNeuralEngineComputeDevice*>(dev);
                    info.ane_available = true;
                    info.ane_core_count = static_cast<int32_t>(ne.totalCoreCount);
                    break;
                }
            }
        }
    }
    return info;
}

Result<std::unique_ptr<AneVit>> AneVit::create(
    const AneVitConfig& cfg,
    Metal4Device* device,
    const Arena2WeightsView* arena2_fallback)
{
    @autoreleasepool {
        auto impl = std::make_shared<Impl>();
        impl->cfg = cfg;
        impl->device = device;
        impl->hw_info = query_ane_hardware();

        if (arena2_fallback != nullptr && arena2_fallback->valid()) {
            impl->arena2_weights = *arena2_fallback;
            impl->has_arena2 = true;
            if (arena2_fallback->position_embedding != nullptr) {
                const size_t n = size_t(kVitPosEmbGrid) * size_t(kVitPosEmbGrid) * size_t(kVitHiddenDim);
                impl->pos_embed_table_fp32.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    impl->pos_embed_table_fp32[i] = vit_bf16_to_fp32(arena2_fallback->position_embedding[i]);
                }
            }
        }

        // Load optional position_embedding.f16 exported alongside CoreML bundles
        if (!cfg.model_dir.empty()) {
            const std::filesystem::path pe_path = cfg.model_dir / "position_embedding.f16";
            std::error_code ec;
            if (impl->pos_embed_table_fp32.empty() && std::filesystem::is_regular_file(pe_path, ec)) {
                const size_t n = size_t(kVitPosEmbGrid) * size_t(kVitPosEmbGrid) * size_t(kVitHiddenDim);
                std::ifstream ifs(pe_path, std::ios::binary);
                std::vector<uint16_t> pe_f16(n);
                if (ifs.read(reinterpret_cast<char*>(pe_f16.data()),
                             static_cast<std::streamsize>(n * sizeof(uint16_t)))) {
                    impl->pos_embed_table_fp32.resize(n);
                    for (size_t i = 0; i < n; ++i) {
                        impl->pos_embed_table_fp32[i] = vit_fp16_to_fp32(pe_f16[i]);
                    }
                }
            }

            // Load any precompiled 4-bucket CoreML models pinned to MLComputeUnitsCPUAndNeuralEngine
            MLModelConfiguration* ml_cfg = [MLModelConfiguration new];
            ml_cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

            for (size_t i = 0; i < kAllVitBuckets.size(); ++i) {
                const uint32_t p = static_cast<uint32_t>(kAllVitBuckets[i]);
                const std::filesystem::path compiled =
                    cfg.model_dir / ("inkling2_vit_p" + std::to_string(p) + ".mlmodelc");
                const std::filesystem::path pkg =
                    cfg.model_dir / ("inkling2_vit_p" + std::to_string(p) + ".mlpackage");

                NSURL* model_url = nil;
                if (std::filesystem::exists(compiled, ec)) {
                    model_url = [NSURL fileURLWithPath:to_nsstring(compiled.string())];
                } else if (std::filesystem::exists(pkg, ec)) {
                    NSError* comp_err = nil;
                    NSURL* pkg_url = [NSURL fileURLWithPath:to_nsstring(pkg.string())];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    model_url = [MLModel compileModelAtURL:pkg_url error:&comp_err];
#pragma clang diagnostic pop
                }

                if (model_url != nil) {
                    NSError* load_err = nil;
                    MLModel* m = [MLModel modelWithContentsOfURL:model_url
                                                   configuration:ml_cfg
                                                           error:&load_err];
                    if (m != nil) {
                        impl->bucket_models[i] = m;
                        impl->hw_info.bucket_models_loaded[i] = true;
                    } else if (cfg.require_ane) {
                        return make_error(ErrorCode::RuntimeError,
                                          "Failed to load ANE ViT bucket P=" + std::to_string(p) + ": " +
                                              format_nserror(load_err, "unknown"));
                    }
                }
            }
        }

        const bool any_ane_loaded = std::any_of(
            impl->hw_info.bucket_models_loaded.begin(),
            impl->hw_info.bucket_models_loaded.end(),
            [](bool b) { return b; });

        if (cfg.require_ane && !any_ane_loaded) {
            return make_error(ErrorCode::NotFound,
                              "require_ane=true but no compiled .mlmodelc buckets found in " +
                                  cfg.model_dir.string());
        }
        if (!any_ane_loaded && !impl->has_arena2 && !cfg.allow_mock_fallback) {
            return make_error(ErrorCode::NotFound,
                              "No CoreML ANE models, no Arena-2 weights, and mock fallback disabled");
        }

        return std::unique_ptr<AneVit>(new AneVit(std::move(impl)));
    }
}

AneHardwareInfo AneVit::hardware_info() const noexcept {
    return impl_ ? impl_->hw_info : AneHardwareInfo{};
}

bool AneVit::has_compiled_bucket(VitBucket bucket) const noexcept {
    return impl_ && impl_->hw_info.bucket_models_loaded[vit_bucket_index(bucket)];
}

bool AneVit::has_position_embedding_table() const noexcept {
    return impl_ && !impl_->pos_embed_table_fp32.empty();
}

namespace {

// Exact Arena-2 BF16/FP32 Vision Tower fallback (ln_pre + 23 ViT layers w/ LayerScale + 2x2 merge + projector)
Result<std::vector<uint16_t>> run_arena2_cpu_vit(
    const PatchifiedImage& p,
    const Arena2WeightsView& w)
{
    const uint32_t N = p.valid_patches;
    const uint32_t S = N + 1u; // CLS + valid_patches
    const uint32_t D = kVitHiddenDim;
    const uint32_t M_mlp = kVitMlpDim;

    // 1. Patch embedding [N, 1200] -> [N, 1024] + pos_embed
    std::vector<float> patches_f32(size_t(N) * kVitPatchDim);
    for (size_t i = 0; i < patches_f32.size(); ++i) {
        patches_f32[i] = vit_fp16_to_fp32(p.patches_fp16[i]);
    }
    std::vector<float> h(size_t(S) * D, 0.0f);

    // CLS token = class_embedding + cls_position_embedding
    for (uint32_t d = 0; d < D; ++d) {
        h[d] = vit_bf16_to_fp32(w.class_embedding[d]) + vit_bf16_to_fp32(w.cls_position_embedding[d]);
    }

    linear_bf16(patches_f32.data(), w.patch_embedding_weight, nullptr,
                h.data() + D, N, D, kVitPatchDim);
    for (uint32_t i = 0; i < N; ++i) {
        float* row = h.data() + size_t(i + 1u) * D;
        const uint16_t* pe = p.pos_embed_fp16.data() + size_t(i) * D;
        for (uint32_t d = 0; d < D; ++d) {
            row[d] += vit_fp16_to_fp32(pe[d]);
        }
    }

    // 2. ln_pre
    std::vector<float> norm_buf(size_t(S) * D);
    for (uint32_t t = 0; t < S; ++t) {
        layernorm_row(h.data() + size_t(t) * D, w.ln_pre_weight, w.ln_pre_bias,
                      norm_buf.data() + size_t(t) * D, D, kVitLayerNormEps);
    }
    h.swap(norm_buf);

    // Scratch buffers for 23 ViT transformer layers
    std::vector<float> q(size_t(S) * D), k(size_t(S) * D), v(size_t(S) * D);
    std::vector<float> attn_ctx(size_t(S) * D), proj_buf(size_t(S) * D);
    std::vector<float> mlp_mid(size_t(S) * M_mlp);
    std::vector<float> scores(S);

    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(kVitHeadDim));

    // 3. ViT Layers (default 23) with LayerScale ls_1.gamma / ls_2.gamma
    for (uint32_t l = 0; l < w.num_layers; ++l) {
        const Arena2VitLayerWeights& lw = w.layers[l];
        for (uint32_t t = 0; t < S; ++t) {
            layernorm_row(h.data() + size_t(t) * D, lw.ln_1_weight, lw.ln_1_bias,
                          norm_buf.data() + size_t(t) * D, D, kVitLayerNormEps);
        }
        linear_bf16(norm_buf.data(), lw.q_weight, lw.q_bias, q.data(), S, D, D);
        linear_bf16(norm_buf.data(), lw.k_weight, lw.k_bias, k.data(), S, D, D);
        linear_bf16(norm_buf.data(), lw.v_weight, lw.v_bias, v.data(), S, D, D);

        std::fill(attn_ctx.begin(), attn_ctx.end(), 0.0f);
        for (uint32_t head = 0; head < kVitNumHeads; ++head) {
            const uint32_t hoff = head * kVitHeadDim;
            for (uint32_t qi = 0; qi < S; ++qi) {
                const float* qv = q.data() + size_t(qi) * D + hoff;
                float max_s = -1e30f;
                for (uint32_t ki = 0; ki < S; ++ki) {
                    const float* kv = k.data() + size_t(ki) * D + hoff;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kVitHeadDim; ++d) dot += qv[d] * kv[d];
                    scores[ki] = dot * inv_sqrt_hd;
                    max_s = std::max(max_s, scores[ki]);
                }
                float sum_e = 0.0f;
                for (uint32_t ki = 0; ki < S; ++ki) {
                    scores[ki] = std::exp(scores[ki] - max_s);
                    sum_e += scores[ki];
                }
                const float inv_sum = 1.0f / sum_e;
                float* out_v = attn_ctx.data() + size_t(qi) * D + hoff;
                for (uint32_t ki = 0; ki < S; ++ki) {
                    const float prob = scores[ki] * inv_sum;
                    const float* vv = v.data() + size_t(ki) * D + hoff;
                    for (uint32_t d = 0; d < kVitHeadDim; ++d) {
                        out_v[d] += prob * vv[d];
                    }
                }
            }
        }

        linear_bf16(attn_ctx.data(), lw.out_weight, lw.out_bias, proj_buf.data(), S, D, D);
        for (uint32_t t = 0; t < S; ++t) {
            float* hr = h.data() + size_t(t) * D;
            const float* pr = proj_buf.data() + size_t(t) * D;
            for (uint32_t d = 0; d < D; ++d) {
                hr[d] += vit_bf16_to_fp32(lw.ls_1_gamma[d]) * pr[d];
            }
        }

        // MLP with LayerScale ls_2.gamma
        for (uint32_t t = 0; t < S; ++t) {
            layernorm_row(h.data() + size_t(t) * D, lw.ln_2_weight, lw.ln_2_bias,
                          norm_buf.data() + size_t(t) * D, D, kVitLayerNormEps);
        }
        linear_bf16(norm_buf.data(), lw.c_fc_weight, lw.c_fc_bias, mlp_mid.data(), S, M_mlp, D);
        for (float& val : mlp_mid) val = gelu_exact(val);
        linear_bf16(mlp_mid.data(), lw.c_proj_weight, lw.c_proj_bias, proj_buf.data(), S, D, M_mlp);
        for (uint32_t t = 0; t < S; ++t) {
            float* hr = h.data() + size_t(t) * D;
            const float* pr = proj_buf.data() + size_t(t) * D;
            for (uint32_t d = 0; d < D; ++d) {
                hr[d] += vit_bf16_to_fp32(lw.ls_2_gamma[d]) * pr[d];
            }
        }
    }

    // 4. Drop CLS + 2x2 Spatial Merge (patches are already in 2x2 merge-group order -> contiguous!)
    const uint32_t M_tok = p.valid_merged_tokens;
    const float* merged_in = h.data() + D; // [M_tok, 4096]
    std::vector<float> proj_mid(size_t(M_tok) * kVitProjHiddenDim);
    linear_bf16(merged_in, w.proj_in_weight, nullptr, proj_mid.data(), M_tok, kVitProjHiddenDim, kVitProjHiddenDim);
    for (float& val : proj_mid) val = gelu_exact(val);

    std::vector<float> out_f32(size_t(M_tok) * kVitOutDim);
    linear_bf16(proj_mid.data(), w.proj_out_weight, nullptr, out_f32.data(), M_tok, kVitOutDim, kVitProjHiddenDim);

    std::vector<uint16_t> out_fp16(out_f32.size());
    for (size_t i = 0; i < out_f32.size(); ++i) {
        out_fp16[i] = vit_fp32_to_fp16(out_f32[i]);
    }
    return out_fp16;
}

// Deterministic lightweight mock fallback when neither .mlmodelc nor Arena-2 weights are loaded
std::vector<uint16_t> run_mock_vit_fallback(const PatchifiedImage& p) {
    const uint32_t M_tok = p.valid_merged_tokens;
    std::vector<uint16_t> out_fp16(size_t(M_tok) * kVitOutDim, 0u);
    for (uint32_t m = 0; m < M_tok; ++m) {
        // Summarize each 2x2 patch group (4 * 1200 = 4800 normalized FP16 pixels) deterministically
        std::array<float, 16> feat{};
        for (uint32_t sub = 0; sub < 4u; ++sub) {
            const uint16_t* patch = p.patches_fp16.data() + size_t(m * 4u + sub) * kVitPatchDim;
            for (uint32_t c = 0; c < 3u; ++c) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < kVitPatchSize * kVitPatchSize; ++k) {
                    sum += vit_fp16_to_fp32(patch[c * (kVitPatchSize * kVitPatchSize) + k]);
                }
                feat[sub * 4u + c] = sum / static_cast<float>(kVitPatchSize * kVitPatchSize);
            }
            feat[sub * 4u + 3u] = static_cast<float>(m + 1u) * 0.001f;
        }
        uint16_t* dst = out_fp16.data() + size_t(m) * kVitOutDim;
        for (uint32_t d = 0; d < kVitOutDim; ++d) {
            const float f0 = feat[d & 15u];
            const float f1 = feat[(d * 7u + 3u) & 15u];
            const float v = std::tanh(0.5f * f0 + 0.25f * f1);
            dst[d] = vit_fp32_to_fp16(v);
        }
    }
    return out_fp16;
}

void populate_bf16_bridge_if_needed(
    VitOutput& out,
    DType gpu_output_dtype,
    Metal4Device* device)
{
    out.gpu_output_dtype = gpu_output_dtype;
    if (gpu_output_dtype != DType::BF16) {
        return;
    }
    const size_t n = out.host_embeds_fp16.size();
    out.host_embeds_bf16.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out.host_embeds_bf16[i] = vit_fp32_to_bf16(vit_fp16_to_fp32(out.host_embeds_fp16[i]));
    }
    if (device != nullptr && device->valid() && n > 0) {
        const size_t bytes = n * sizeof(uint16_t);
        auto mb = device->alloc_buffer(
            align_up(bytes, kPageSize),
            BufferStorageMode::Shared, /*untracked=*/true, "ane_vit_bf16_embeds");
        if (mb && mb->contents() != nullptr) {
            std::memcpy(mb->contents(), out.host_embeds_bf16.data(), bytes);
            out.bf16_gpu_buffer = std::move(*mb);
        }
    }
}

Result<VitOutput> run_ane_coreml_sync(
    MLModel* model,
    const PatchifiedImage& p,
    Metal4Device* device,
    bool enable_iosurface,
    DType gpu_output_dtype)
{
    @autoreleasepool {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t P = static_cast<uint32_t>(p.bucket);
        const uint32_t M_bucket = vit_bucket_merged_tokens(p.bucket);

        CVPixelBufferRef pb_patches = nullptr;
        CVPixelBufferRef pb_posemb = nullptr;
        CVPixelBufferRef pb_mask = nullptr;
        auto cleanup_inputs = [&]() {
            if (pb_patches) CVPixelBufferRelease(pb_patches);
            if (pb_posemb) CVPixelBufferRelease(pb_posemb);
            if (pb_mask) CVPixelBufferRelease(pb_mask);
        };

        auto arr_patches = make_iosurface_mlarray(
            P, kVitPatchDim, @[@1, @(P), @(kVitPatchDim)], p.patches_fp16, &pb_patches);
        if (!arr_patches) { cleanup_inputs(); return std::unexpected(arr_patches.error()); }

        auto arr_posemb = make_iosurface_mlarray(
            P, kVitHiddenDim, @[@1, @(P), @(kVitHiddenDim)], p.pos_embed_fp16, &pb_posemb);
        if (!arr_posemb) { cleanup_inputs(); return std::unexpected(arr_posemb.error()); }

        auto arr_mask = make_iosurface_mlarray(
            1u, P + 1u, @[@1, @1, @1, @(P + 1u)], p.attn_mask_fp16, &pb_mask);
        if (!arr_mask) { cleanup_inputs(); return std::unexpected(arr_mask.error()); }

        NSError* err = nil;
        MLDictionaryFeatureProvider* inputs = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{
                @"patches": *arr_patches,
                @"pos_embed": *arr_posemb,
                @"attn_mask": *arr_mask,
            }
            error:&err];
        if (!inputs) {
            cleanup_inputs();
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "Failed to build CoreML input feature provider"));
        }

        // Pre-allocate zero-copy IOSurface output backing (NEVER lock before prediction!)
        ZeroCopyIOSurfaceBuffer out_surf;
        MLPredictionOptions* opts = [MLPredictionOptions new];
        MLMultiArray* out_backing_arr = nil;
        if (enable_iosurface) {
            auto s_res = ZeroCopyIOSurfaceBuffer::create_fp16(M_bucket, kVitOutDim, device, "ane_vit_output");
            if (s_res) {
                out_surf = std::move(*s_res);
                if (out_surf.is_iosurface_backed() && out_surf.impl()->pixel_buffer != nullptr) {
                    out_backing_arr = [[MLMultiArray alloc]
                        initWithPixelBuffer:out_surf.impl()->pixel_buffer
                                      shape:@[@1, @(M_bucket), @(kVitOutDim)]];
                    if (out_backing_arr) {
                        opts.outputBackings = @{ @"image_embeds": out_backing_arr };
                    }
                }
            }
        }

        id<MLFeatureProvider> pred = [model predictionFromFeatures:inputs options:opts error:&err];
        cleanup_inputs();
        if (!pred) {
            return make_error(ErrorCode::RuntimeError,
                              format_nserror(err, "CoreML ANE ViT prediction failed"));
        }

        MLMultiArray* out_arr = [pred featureValueForName:@"image_embeds"].multiArrayValue;
        if (!out_arr) {
            return make_error(ErrorCode::RuntimeError, "CoreML model missing output 'image_embeds'");
        }

        const bool backing_used = (out_backing_arr != nil && out_arr == out_backing_arr);
        VitOutput result;
        result.bucket = p.bucket;
        result.valid_merged_tokens = p.valid_merged_tokens;
        result.bucket_merged_tokens = M_bucket;
        result.hidden_dim = kVitOutDim;
        result.backend = VitBackend::AneCoreML;

        if (backing_used && out_surf.valid()) {
            auto host_res = out_surf.read_fp16_rows(p.valid_merged_tokens);
            if (!host_res) return std::unexpected(host_res.error());
            result.host_embeds_fp16 = std::move(*host_res);

            // If MetalBuffer is a non-zero-copy fallback staging buffer, mirror ANE output into it
            if (out_surf.has_metal_bridge() && !out_surf.used_zero_copy_metal_bridge() &&
                out_surf.metal_buffer().contents() != nullptr) {
                std::memcpy(out_surf.metal_buffer().contents(),
                            result.host_embeds_fp16.data(),
                            result.host_embeds_fp16.size() * sizeof(uint16_t));
            }
            result.used_zero_copy_iosurface =
                out_surf.is_iosurface_backed() &&
                (device == nullptr || out_surf.used_zero_copy_metal_bridge());
            result.surface_output = std::move(out_surf);
        } else {
            // CoreML allocated its own output MLMultiArray; copy valid rows out cleanly
            result.host_embeds_fp16.resize(size_t(p.valid_merged_tokens) * kVitOutDim);
            uint16_t* dst_ptr = result.host_embeds_fp16.data();
            const size_t dst_bytes = result.host_embeds_fp16.size() * sizeof(uint16_t);
            [out_arr getBytesWithHandler:^(const void* bytes, NSInteger size) {
                const size_t copy_bytes = std::min(static_cast<size_t>(size), dst_bytes);
                std::memcpy(dst_ptr, bytes, copy_bytes);
            }];
            result.used_zero_copy_iosurface = false;
            if (out_surf.valid()) {
                (void)out_surf.write_fp16_rows(result.host_embeds_fp16);
                result.surface_output = std::move(out_surf);
            }
        }

        populate_bf16_bridge_if_needed(result, gpu_output_dtype, device);
        const auto t1 = std::chrono::steady_clock::now();
        result.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return result;
    }
}

Result<VitOutput> encode_patchified_with_impl(
    const std::shared_ptr<AneVit::Impl>& impl,
    const PatchifiedImage& p)
{
    if (!impl) {
        return make_error(ErrorCode::InvalidArgument, "AneVit is not initialized");
    }

    const size_t bidx = vit_bucket_index(p.bucket);
    if (impl->bucket_models[bidx] != nil) {
        return run_ane_coreml_sync(
            impl->bucket_models[bidx], p, impl->device,
            impl->cfg.enable_iosurface_zero_copy, impl->cfg.gpu_output_dtype);
    }

    // Clean Arena-2 CPU / Mock fallback path when .mlmodelc bundles haven't been exported yet
    const auto t0 = std::chrono::steady_clock::now();
    VitOutput out;
    out.bucket = p.bucket;
    out.valid_merged_tokens = p.valid_merged_tokens;
    out.bucket_merged_tokens = vit_bucket_merged_tokens(p.bucket);
    out.hidden_dim = kVitOutDim;

    if (impl->has_arena2) {
        auto emb = run_arena2_cpu_vit(p, impl->arena2_weights);
        if (!emb) return std::unexpected(emb.error());
        out.host_embeds_fp16 = std::move(*emb);
        out.backend = VitBackend::Arena2CpuFallback;
    } else if (impl->cfg.allow_mock_fallback) {
        out.host_embeds_fp16 = run_mock_vit_fallback(p);
        out.backend = VitBackend::MockFallback;
    } else {
        return make_error(ErrorCode::NotFound, "Requested ViT bucket is not loaded and fallbacks disabled");
    }

    // Populate IOSurface output buffer (and zero-copy MetalBuffer bridge when GPU is active)
    if (impl->cfg.enable_iosurface_zero_copy) {
        auto surf_res = ZeroCopyIOSurfaceBuffer::create_fp16(
            out.bucket_merged_tokens, kVitOutDim, impl->device, "vit_fallback_iosurface");
        if (surf_res) {
            if (auto st = surf_res->write_fp16_rows(out.host_embeds_fp16); st) {
                out.used_zero_copy_iosurface = surf_res->used_zero_copy_metal_bridge();
                out.surface_output = std::move(*surf_res);
            }
        }
    }

    populate_bf16_bridge_if_needed(out, impl->cfg.gpu_output_dtype, impl->device);
    const auto t1 = std::chrono::steady_clock::now();
    out.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

} // namespace

Result<VitOutput> AneVit::encode_patchified_sync(const PatchifiedImage& p) {
    return encode_patchified_with_impl(impl_, p);
}

Result<VitOutput> AneVit::encode_image_sync(const ImageInput& image) {
    if (!impl_) {
        return make_error(ErrorCode::InvalidArgument, "AneVit is not initialized");
    }
    auto p = patchify_image(image, impl_->pos_embed_table_fp32);
    if (!p) return std::unexpected(p.error());
    return encode_patchified_with_impl(impl_, *p);
}

std::future<Result<VitOutput>> AneVit::encode_patchified_async(
    PatchifiedImage patchified,
    SharedEvent* signal_event,
    uint64_t signal_value)
{
    auto prom = std::make_shared<std::promise<Result<VitOutput>>>();
    auto fut = prom->get_future();
    if (!impl_) {
        prom->set_value(make_error(ErrorCode::InvalidArgument, "AneVit is not initialized"));
        return fut;
    }

    auto moved_patch = std::make_shared<PatchifiedImage>(std::move(patchified));
    // Capture shared_ptr<Impl> (NOT raw `this`) so moving/destroying AneVit while async
    // work is in flight is 100% memory-safe.
    std::shared_ptr<Impl> impl_ref = impl_;

    // Dispatch on high-priority GCD queue so 16-Core ANE execution overlaps concurrently
    // with GPU text-prefix prefill on the main/engine thread.
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            auto res = encode_patchified_with_impl(impl_ref, *moved_patch);
            if (signal_event != nullptr && signal_event->valid() && signal_value > 0) {
                signal_event->set_signaled_value(signal_value);
            }
            prom->set_value(std::move(res));
        }
    });
    return fut;
}

std::future<Result<VitOutput>> AneVit::encode_image_async(
    const ImageInput& image,
    SharedEvent* signal_event,
    uint64_t signal_value)
{
    auto prom = std::make_shared<std::promise<Result<VitOutput>>>();
    auto fut = prom->get_future();
    if (!impl_) {
        prom->set_value(make_error(ErrorCode::InvalidArgument, "AneVit is not initialized"));
        return fut;
    }

    auto patch_res = patchify_image(image, impl_->pos_embed_table_fp32);
    if (!patch_res) {
        prom->set_value(std::unexpected(patch_res.error()));
        return fut;
    }
    return encode_patchified_async(std::move(*patch_res), signal_event, signal_value);
}

} // namespace octoling
