#include "octoling/kv_cache.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <utility>

namespace octoling {

namespace {

// Monotonic synthetic GPU VA generator for sandboxed / CPU-mock mode (16 KiB aligned)
std::atomic<uint64_t> g_mock_gpu_va_cursor{0x0000'0100'0000'0000ULL};

GPUAddress alloc_mock_va(size_t aligned_bytes) noexcept {
    // Add 16 KiB guard gap between buffers so synthetic addresses never overlap
    const uint64_t step = static_cast<uint64_t>(align_up(aligned_bytes, kPageSize) + kPageSize);
    return g_mock_gpu_va_cursor.fetch_add(step, std::memory_order_relaxed);
}

} // namespace

// =============================================================================
// IEEE FP16, BF16, and OCP FP8 E4M3FN Reference Conversions
// =============================================================================

uint16_t fp32_to_fp16(float x) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t exp = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign); // Underflow -> signed zero
    }
    if (unbiased < -14) {
        // Subnormal FP16
        const uint32_t full_mant = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u; // 14..24
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t h_mant = full_mant >> shift;
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (h_mant & 1u) != 0)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }

    // Normal FP16 with RNE rounding
    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t round_bit = 0x1000u;
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > round_bit || (rem == round_bit && (h_mant & 1u) != 0)) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            if (h_exp + 1u >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal: normalize
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return std::bit_cast<float>(sign | f_exp | (m << 13));
    }
    if (exp == 31u) {
        const uint32_t f_mant = (mant != 0) ? ((mant << 13) | 0x400000u) : 0u;
        return std::bit_cast<float>(sign | 0x7F800000u | f_mant);
    }

    const uint32_t f_exp = (exp + 112u) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

uint16_t fp32_to_bf16(float x) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // Quiet NaN
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_fp32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

uint8_t fp32_to_e4m3_clamped(float x) noexcept {
    // OCP FP8 E4M3FN: 1 sign, 4 exp (bias 7), 3 mant.
    // Max finite = 448.0 (0x7E / 0xFE). 0x7F / 0xFF are NaN and NEVER emitted here.
    if (std::isnan(x)) {
        return 0x00u;
    }
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= kFP8E4M3MaxFinite) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (ax == 0.0f) {
        return sign;
    }

    const uint32_t f = std::bit_cast<uint32_t>(ax);
    const int32_t unbiased = static_cast<int32_t>((f >> 23) & 0xFFu) - 127;
    const uint32_t mant = f & 0x7FFFFFu;

    // Min subnormal is 2^-9; half of min subnormal is 2^-10 (rounds to 0 at tie-to-even)
    if (unbiased < -10) {
        return sign;
    }

    if (unbiased < -6) {
        // Subnormal E4M3: value = m * 2^-9, m in [0..7] (or rounds up to 0x08 normal)
        const uint32_t full_mant = mant | 0x800000u; // 1.mant * 2^23
        // Shift from bit 23 down to 2^-9 scale: shift = (-6 - unbiased) + 20 = 14 - unbiased (in 21..24)
        const uint32_t shift = static_cast<uint32_t>(-6 - unbiased) + 20u;
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t q = full_mant >> shift;
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (q & 1u) != 0)) {
            ++q;
        }
        // q == 8 becomes 0x08 (exp=1, mant=0), which is exact!
        return static_cast<uint8_t>(sign | (q & 0x7Fu));
    }

    // Normal E4M3: biased exp = unbiased + 7 in [1..15], 3 mantissa bits (shift = 20)
    uint32_t e = static_cast<uint32_t>(unbiased + 7);
    uint32_t m = mant >> 20;
    const uint32_t rem = mant & 0xFFFFFu;
    constexpr uint32_t kRoundBit = 0x80000u;
    if (rem > kRoundBit || (rem == kRoundBit && (m & 1u) != 0)) {
        ++m;
        if (m == 8u) {
            m = 0;
            ++e;
        }
    }
    // Clamp strictly below NaN (0x7F -> 0x7E)
    uint32_t mag = (e << 3) | m;
    if (mag >= 0x7Fu) {
        mag = 0x7Eu;
    }
    return static_cast<uint8_t>(sign | mag);
}

float e4m3_to_fp32(uint8_t v) noexcept {
    const uint32_t sign = static_cast<uint32_t>(v & 0x80u) << 24;
    const uint32_t exp = (v >> 3) & 0x0Fu;
    const uint32_t mant = v & 0x07u;

    if (exp == 0x0Fu && mant == 0x07u) {
        return std::bit_cast<float>(sign | 0x7FC00000u); // NaN
    }
    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal: mant * 2^-9
        const float val = std::ldexp(static_cast<float>(mant), -9);
        return (sign != 0) ? -val : val;
    }
    const uint32_t f_exp = (exp + 120u) << 23; // exp - 7 + 127 = exp + 120
    const uint32_t f_mant = mant << 20;
    return std::bit_cast<float>(sign | f_exp | f_mant);
}

uint16_t quantize_k_head_t1(std::span<const float, kHeadDim> k_in,
                            std::span<uint8_t, kHeadDim> k_out) noexcept
{
    float amax = 0.0f;
    for (float v : k_in) {
        if (std::isfinite(v)) {
            amax = std::max(amax, std::fabs(v));
        }
    }
    if (amax == 0.0f) {
        std::memset(k_out.data(), 0, kHeadDim);
        return fp32_to_fp16(1.0f);
    }

    const float raw_scale = amax / kFP8E4M3MaxFinite;
    uint16_t scale_h = fp32_to_fp16(raw_scale);
    if (scale_h == 0u) {
        scale_h = 1u; // Min positive FP16 subnormal
    }
    // Round scale UP by 1 ULP in FP16 if downward rounding would allow amax/scale > 448.0
    if (scale_h < 0x7BFFu && fp16_to_fp32(scale_h) * kFP8E4M3MaxFinite < amax) {
        ++scale_h;
    }
    if (scale_h >= 0x7C00u) {
        scale_h = 0x7BFFu; // Max finite FP16 (65504.0)
    }

    const float inv_scale = 1.0f / fp16_to_fp32(scale_h);
    for (size_t i = 0; i < kHeadDim; ++i) {
        const float val = std::isfinite(k_in[i]) ? (k_in[i] * inv_scale) : 0.0f;
        k_out[i] = fp32_to_e4m3_clamped(val);
    }
    return scale_h;
}

void dequantize_k_head_t1(std::span<const uint8_t, kHeadDim> k_in,
                          uint16_t scale_fp16,
                          std::span<float, kHeadDim> k_out) noexcept
{
    const float scale = fp16_to_fp32(scale_fp16);
    for (size_t i = 0; i < kHeadDim; ++i) {
        k_out[i] = e4m3_to_fp32(k_in[i]) * scale;
    }
}

uint16_t quantize_v_head_t1(std::span<const float, kHeadDim> v_in,
                            std::span<int8_t, kHeadDim> v_out) noexcept
{
    float amax = 0.0f;
    for (float v : v_in) {
        if (std::isfinite(v)) {
            amax = std::max(amax, std::fabs(v));
        }
    }
    if (amax == 0.0f) {
        std::memset(v_out.data(), 0, kHeadDim);
        return fp32_to_fp16(1.0f);
    }

    uint16_t scale_h = fp32_to_fp16(amax / 127.0f);
    if (scale_h == 0u) {
        scale_h = 1u;
    }
    if (scale_h < 0x7BFFu && fp16_to_fp32(scale_h) * 127.0f < amax) {
        ++scale_h;
    }
    if (scale_h >= 0x7C00u) {
        scale_h = 0x7BFFu;
    }

    const float inv_scale = 1.0f / fp16_to_fp32(scale_h);
    for (size_t i = 0; i < kHeadDim; ++i) {
        const float scaled = std::isfinite(v_in[i]) ? (v_in[i] * inv_scale) : 0.0f;
        const long q = std::lround(std::clamp(scaled, -127.0f, 127.0f));
        v_out[i] = static_cast<int8_t>(std::clamp(q, -127L, 127L));
    }
    return scale_h;
}

void dequantize_v_head_t1(std::span<const int8_t, kHeadDim> v_in,
                          uint16_t scale_fp16,
                          std::span<float, kHeadDim> v_out) noexcept
{
    const float scale = fp16_to_fp32(scale_fp16);
    for (size_t i = 0; i < kHeadDim; ++i) {
        v_out[i] = static_cast<float>(v_in[i]) * scale;
    }
}

// =============================================================================
// KVStorageBuffer
// =============================================================================

KVStorageBuffer::~KVStorageBuffer() {
    if (owns_host_ && host_ptr_ != nullptr && byte_size_ > 0) {
        ::munmap(host_ptr_, byte_size_);
    }
}

KVStorageBuffer::KVStorageBuffer(KVStorageBuffer&& other) noexcept
    : metal_buf_(std::move(other.metal_buf_)),
      host_ptr_(other.host_ptr_),
      owns_host_(other.owns_host_),
      byte_size_(other.byte_size_),
      gpu_va_(other.gpu_va_)
{
    other.host_ptr_ = nullptr;
    other.owns_host_ = false;
    other.byte_size_ = 0;
    other.gpu_va_ = 0;
}

KVStorageBuffer& KVStorageBuffer::operator=(KVStorageBuffer&& other) noexcept {
    if (this != &other) {
        if (owns_host_ && host_ptr_ != nullptr && byte_size_ > 0) {
            ::munmap(host_ptr_, byte_size_);
        }
        metal_buf_ = std::move(other.metal_buf_);
        host_ptr_ = other.host_ptr_;
        owns_host_ = other.owns_host_;
        byte_size_ = other.byte_size_;
        gpu_va_ = other.gpu_va_;

        other.host_ptr_ = nullptr;
        other.owns_host_ = false;
        other.byte_size_ = 0;
        other.gpu_va_ = 0;
    }
    return *this;
}

Result<KVStorageBuffer> KVStorageBuffer::allocate(
    size_t bytes,
    Metal4Device* device,
    MetalHeap* heap,
    ResidencySet* residency_set,
    BufferStorageMode storage_mode,
    std::string_view label,
    GPUAddress mock_va_base)
{
    if (bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "KVStorageBuffer allocation size must be > 0");
    }

    const size_t aligned_bytes = align_up(bytes, kPageSize);
    KVStorageBuffer out;

    if (device != nullptr && device->valid()) {
        Result<MetalBuffer> buf_res = make_error(ErrorCode::OutOfMemory, "uninitialized");
        bool from_heap = false;
        if (heap != nullptr && heap->valid() && !heap->is_placement() &&
            heap->max_available_size(kPageSize) >= aligned_bytes) {
            buf_res = heap->alloc_buffer(aligned_bytes, label);
            from_heap = buf_res.has_value();
        }
        if (!buf_res) {
            buf_res = device->alloc_buffer(aligned_bytes, storage_mode, /*untracked=*/true, label);
        }
        if (!buf_res) {
            return std::unexpected(buf_res.error());
        }
        if (residency_set != nullptr && residency_set->valid() && !from_heap) {
            residency_set->add_buffer(*buf_res);
        }
        out.metal_buf_ = std::move(*buf_res);
        out.host_ptr_ = out.metal_buf_.contents();
        out.owns_host_ = false;
        out.byte_size_ = out.metal_buf_.length();
        out.gpu_va_ = out.metal_buf_.gpu_address();
        return out;
    }

    // Sandboxed / CPU-mock path: anonymous 16 KiB-aligned demand-zero VM mapping
    void* ptr = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED) {
        return make_error(ErrorCode::OutOfMemory,
                          "mmap(MAP_ANON) failed for mock KV buffer (" + std::string(label) + ")");
    }
    out.host_ptr_ = ptr;
    out.owns_host_ = true;
    out.byte_size_ = aligned_bytes;
    out.gpu_va_ = (mock_va_base != 0) ? mock_va_base : alloc_mock_va(aligned_bytes);
    return out;
}

// =============================================================================
// Zero-Spike Prefill Scratchpad (<= 350 MiB Hard Cap Enforced)
// =============================================================================

PrefillScratchpadBudget compute_prefill_scratchpad_budget(
    uint32_t chunk_size,
    uint32_t batch_size,
    KVFormat /*fmt*/) noexcept
{
    PrefillScratchpadBudget b;
    b.chunk_size = chunk_size;
    b.batch_size = std::max(batch_size, 1u);
    const size_t M = static_cast<size_t>(chunk_size);
    const size_t B = static_cast<size_t>(b.batch_size);

    // 1. FP32 residuals + 8 AttnRes blocks + 2 prior-pass blocks + sublayer delta
    //    (2 + 8 + 2) * M * 2304 * 4 B = 108 MiB at C=1024
    b.residuals_bytes = align_up(12u * M * ModelConfig::d_model * sizeof(float), kPageSize);

    // 2. Family A Q/G/K/V/R/Sink + 3-input buffers (x_q, x_k, x_v)
    //    x_q/k/v (3*2304*2) + Q(3072*2) + G(3072*2) + K(1024*2) + V(1024*2) + R(384*4) + Sink(24*4)
    const size_t per_tok_qkv =
        (3u * ModelConfig::d_model + 2u * ModelConfig::q_dim + 2u * ModelConfig::kv_dim) * 2u +
        (ModelConfig::n_heads * ModelConfig::d_rel + ModelConfig::n_heads) * sizeof(float);
    b.qkv_rel_sink_bytes = align_up(M * per_tok_qkv, kPageSize);

    // 3. Family C MoE workspace: moe_in (BF16) + h_ff (M*8*1152 BF16) + router/plan/sorted + hot staging
    const size_t moe_core =
        M * ModelConfig::d_model * 2u +
        M * ModelConfig::top_k * ModelConfig::d_ff * 2u +
        M * ModelConfig::top_k * (sizeof(uint32_t) * 2u + sizeof(float)) +
        kPageSize * 2u; // MoePlanHeader + expert counts/offsets/buckets
    // Dynamic hot-expert activation quant / staging buffer (bounded to chunk size)
    const size_t moe_staging = M * ModelConfig::d_model * sizeof(float);
    b.moe_workspace_bytes = align_up(moe_core + moe_staging, kPageSize);

    // 4. Family B Split-K partial (m, l, o) for P <= 40 splits (zero [C, S] materialization!)
    const size_t splitk_elems = std::max(B, size_t(16)) * size_t(kM5MaxGpuCores) *
                                size_t(ModelConfig::n_heads) * size_t(ModelConfig::head_dim + 2u);
    b.splitk_partial_bytes = align_up(splitk_elems * sizeof(float), kPageSize);

    // 5. Attention output (M * 3072 * 2 B) + final-token FP32 logits (<= B active seqs * 201,088 * 4 B)
    const size_t attn_out_bytes = M * ModelConfig::q_dim * 2u;
    const size_t logits_rows = std::min(B, size_t(32));
    const size_t logits_bytes = logits_rows * size_t(ModelConfig::padded_vocab_size) * sizeof(float);
    b.attn_logits_bytes = align_up(attn_out_bytes + logits_bytes, kPageSize);

    b.total_bytes = b.residuals_bytes + b.qkv_rel_sink_bytes + b.moe_workspace_bytes +
                    b.splitk_partial_bytes + b.attn_logits_bytes;
    b.hard_cap_bytes = kMaxPrefillScratchpadBytes;
    return b;
}

Result<PrefillScratchpad> PrefillScratchpad::create(
    size_t capacity_bytes,
    Metal4Device* device,
    ResidencySet* residency_set,
    BufferStorageMode storage_mode)
{
    if (capacity_bytes == 0) {
        return make_error(ErrorCode::InvalidArgument, "PrefillScratchpad capacity must be > 0");
    }
    const size_t aligned_cap = align_up(capacity_bytes, kPageSize);
    if (aligned_cap > kMaxPrefillScratchpadBytes) {
        return make_error(ErrorCode::OutOfMemory,
                          "PrefillScratchpad requested " + std::to_string(aligned_cap) +
                              " bytes, exceeding strict 350 MiB hard cap (" +
                              std::to_string(kMaxPrefillScratchpadBytes) + " bytes)");
    }

    PrefillScratchpad pad;
    if (device != nullptr && device->valid()) {
        auto heap_res = device->create_heap(aligned_cap, storage_mode, /*untracked=*/true,
                                            /*placement=*/false, "octoling_prefill_scratch_heap");
        if (heap_res) {
            pad.heap_ = std::move(*heap_res);
            if (residency_set != nullptr && residency_set->valid()) {
                residency_set->add_heap(pad.heap_);
            }
        }
    }

    auto buf_res = KVStorageBuffer::allocate(
        aligned_cap, device, pad.heap_.valid() ? &pad.heap_ : nullptr,
        residency_set, storage_mode, "octoling_prefill_scratchpad");
    if (!buf_res) {
        return std::unexpected(buf_res.error());
    }
    pad.buffer_ = std::move(*buf_res);
    pad.cursor_ = 0;
    pad.peak_ = 0;
    return pad;
}

Result<ScratchSlice> PrefillScratchpad::allocate_slice(size_t bytes, size_t alignment) {
    if (!buffer_.valid()) {
        return make_error(ErrorCode::InvalidArgument, "PrefillScratchpad is not initialized");
    }
    if (alignment == 0 || (alignment & (alignment - 1u)) != 0) {
        return make_error(ErrorCode::AlignmentError, "Scratchpad alignment must be a power of 2");
    }
    const size_t aligned_off = align_up(cursor_, alignment);
    if (aligned_off > buffer_.byte_size() || bytes > buffer_.byte_size() - aligned_off) {
        return make_error(ErrorCode::OutOfMemory,
                          "PrefillScratchpad exhausted (<= 350 MiB zero-spike budget enforced)");
    }
    cursor_ = aligned_off + bytes;
    peak_ = std::max(peak_, cursor_);

    ScratchSlice slice;
    slice.gpu_va = buffer_.gpu_address() + aligned_off;
    slice.host_ptr = buffer_.host_ptr()
                         ? static_cast<void*>(static_cast<uint8_t*>(buffer_.host_ptr()) + aligned_off)
                         : nullptr;
    slice.offset = aligned_off;
    slice.bytes = bytes;
    return slice;
}

// =============================================================================
// KVCacheManager
// =============================================================================

Result<std::unique_ptr<KVCacheManager>> KVCacheManager::create(
    const KVCacheConfig& cfg,
    Metal4Device* device,
    ResidencySet* residency_set)
{
    if (!is_valid_kv_format(cfg.format)) {
        return make_error(ErrorCode::Unsupported,
                          "Unsupported KVFormat: only T1_FP8K_INT8V and BF16 are supported (T2/T3 deleted)");
    }
    if (cfg.max_seqs == 0) {
        return make_error(ErrorCode::InvalidArgument, "KVCacheConfig::max_seqs must be > 0");
    }
    if (cfg.max_pages_per_seq == 0 || cfg.max_pages_per_seq > kMaxPagesPerSeq1M) {
        return make_error(ErrorCode::InvalidArgument,
                          "KVCacheConfig::max_pages_per_seq must be in [1 .. 16384]");
    }
    if (cfg.prefill_scratchpad_bytes == 0 || cfg.prefill_scratchpad_bytes > kMaxPrefillScratchpadBytes) {
        return make_error(ErrorCode::OutOfMemory,
                          "KVCacheConfig::prefill_scratchpad_bytes violates strict <= 350 MiB hard cap");
    }

    const size_t block_total_bytes = kv_global_total_block_bytes(cfg.format);
    constexpr uint32_t kMaxGlobalBlocks =
        static_cast<uint32_t>(INT32_MAX / static_cast<int32_t>(kNumGlobalStreams));
    uint32_t num_blocks = cfg.total_global_blocks;
    if (num_blocks == 0) {
        const size_t derived = cfg.global_pool_budget_bytes / block_total_bytes;
        if (derived == 0 || derived > static_cast<size_t>(kMaxGlobalBlocks)) {
            return make_error(ErrorCode::InvalidArgument,
                              "global_pool_budget_bytes cannot fit a valid Global KV block count");
        }
        num_blocks = static_cast<uint32_t>(derived);
    } else if (num_blocks > kMaxGlobalBlocks) {
        return make_error(ErrorCode::InvalidArgument,
                          "KVCacheConfig::total_global_blocks exceeds int32 stream-page index limit");
    }
    if (static_cast<size_t>(num_blocks) > (SIZE_MAX - kPageSize) / kv_global_k_block_bytes(cfg.format)) {
        return make_error(ErrorCode::InvalidArgument,
                          "KVCacheConfig::total_global_blocks overflows byte size");
    }

    auto mgr = std::unique_ptr<KVCacheManager>(new KVCacheManager(cfg));
    mgr->total_blocks_ = num_blocks;

    // Select or create permanent ResidencySet when running on live Metal 4 GPU
    ResidencySet* active_rs = residency_set;
    const bool has_gpu = (device != nullptr && device->valid());
    if (has_gpu && (active_rs == nullptr || !active_rs->valid())) {
        auto rs_res = device->create_residency_set(64, "octoling_kv_residency_set");
        if (!rs_res) {
            return std::unexpected(rs_res.error());
        }
        mgr->owned_residency_set_ = std::move(*rs_res);
        active_rs = &mgr->owned_residency_set_;
    }

    // Compute exact 16 KiB-aligned slab sizes
    const size_t global_k_bytes = align_up(size_t(num_blocks) * kv_global_k_block_bytes(cfg.format), kPageSize);
    const size_t global_v_bytes = align_up(size_t(num_blocks) * kv_global_v_block_bytes(cfg.format), kPageSize);
    const size_t global_scale_bytes =
        (cfg.format == KVFormat::T1_FP8K_INT8V)
            ? align_up(size_t(num_blocks) * kv_global_scale_block_bytes(cfg.format), kPageSize)
            : 0u;
    const size_t page_tables_bytes = align_up(
        size_t(cfg.max_seqs) * size_t(kNumGlobalStreams) * size_t(cfg.max_pages_per_seq) * sizeof(int32_t),
        kPageSize);

    const size_t swa_plane_bytes = align_up(size_t(cfg.max_seqs) * kv_swa_plane_bytes_per_seq(cfg.format), kPageSize);
    const size_t swa_scale_bytes =
        (cfg.format == KVFormat::T1_FP8K_INT8V)
            ? align_up(size_t(cfg.max_seqs) * kv_swa_scale_plane_bytes_per_seq(cfg.format), kPageSize)
            : 0u;
    const size_t sconv_bytes = align_up(size_t(cfg.max_seqs) * kSConvBytesPerSeq, kPageSize);
    const size_t attnres_bytes = align_up(size_t(cfg.max_seqs) * kAttnResPriorPassStride, kPageSize);
    const size_t seq_u32_bytes = align_up(size_t(cfg.max_seqs) * sizeof(uint32_t), kPageSize);
    const size_t meta_bytes = kPageSize;

    // Optional pre-allocated untracked MTLHeaps on GPU
    if (has_gpu && cfg.use_metal_heap) {
        const size_t global_heap_sz = global_k_bytes + global_v_bytes + 2u * global_scale_bytes + kPageSize * 4u;
        if (global_heap_sz <= device->info().max_buffer_length) {
            auto gh = device->create_heap(global_heap_sz, cfg.storage_mode, /*untracked=*/true,
                                          /*placement=*/false, "octoling_global_kv_heap");
            if (gh) {
                mgr->global_kv_heap_ = std::move(*gh);
                active_rs->add_heap(mgr->global_kv_heap_);
            }
        }
        const size_t pinned_heap_sz =
            2u * swa_plane_bytes + 2u * swa_scale_bytes + sconv_bytes + attnres_bytes + kPageSize * 8u;
        if (pinned_heap_sz <= device->info().max_buffer_length) {
            auto ph = device->create_heap(pinned_heap_sz, cfg.storage_mode, /*untracked=*/true,
                                          /*placement=*/false, "octoling_pinned_swa_sconv_heap");
            if (ph) {
                mgr->pinned_state_heap_ = std::move(*ph);
                active_rs->add_heap(mgr->pinned_state_heap_);
            }
        }
    }

    MetalHeap* g_heap = mgr->global_kv_heap_.valid() ? &mgr->global_kv_heap_ : nullptr;
    MetalHeap* p_heap = mgr->pinned_state_heap_.valid() ? &mgr->pinned_state_heap_ : nullptr;

    // Allocate Global KV pool slabs
    {
        auto r = KVStorageBuffer::allocate(global_k_bytes, device, g_heap, active_rs,
                                           cfg.storage_mode, "kv_global_k_pool");
        if (!r) return std::unexpected(r.error());
        mgr->global_k_pool_ = std::move(*r);
    }
    {
        auto r = KVStorageBuffer::allocate(global_v_bytes, device, g_heap, active_rs,
                                           cfg.storage_mode, "kv_global_v_pool");
        if (!r) return std::unexpected(r.error());
        mgr->global_v_pool_ = std::move(*r);
    }
    if (global_scale_bytes > 0) {
        auto rk = KVStorageBuffer::allocate(global_scale_bytes, device, g_heap, active_rs,
                                            cfg.storage_mode, "kv_global_k_scales");
        if (!rk) return std::unexpected(rk.error());
        mgr->global_k_scales_ = std::move(*rk);

        auto rv = KVStorageBuffer::allocate(global_scale_bytes, device, g_heap, active_rs,
                                            cfg.storage_mode, "kv_global_v_scales");
        if (!rv) return std::unexpected(rv.error());
        mgr->global_v_scales_ = std::move(*rv);
    }

    // GPU-readable page tables (always Shared for CPU write -> GPU read)
    {
        auto r = KVStorageBuffer::allocate(page_tables_bytes, device, nullptr, active_rs,
                                           BufferStorageMode::Shared, "kv_page_tables");
        if (!r) return std::unexpected(r.error());
        mgr->page_tables_ = std::move(*r);
        if (mgr->page_tables_.host_ptr() != nullptr) {
            auto* pt = static_cast<int32_t*>(mgr->page_tables_.host_ptr());
            const size_t total_entries =
                size_t(cfg.max_seqs) * size_t(kNumGlobalStreams) * size_t(cfg.max_pages_per_seq);
            std::fill_n(pt, total_entries, -1);
        }
    }

    // Allocate Pinned 40x SWA rings, 192x SConv(k=4) states, and AttnRes prior-pass slots
    {
        auto rk = KVStorageBuffer::allocate(swa_plane_bytes, device, p_heap, active_rs,
                                            cfg.storage_mode, "kv_swa_k_rings");
        if (!rk) return std::unexpected(rk.error());
        mgr->swa_k_rings_ = std::move(*rk);

        auto rv = KVStorageBuffer::allocate(swa_plane_bytes, device, p_heap, active_rs,
                                            cfg.storage_mode, "kv_swa_v_rings");
        if (!rv) return std::unexpected(rv.error());
        mgr->swa_v_rings_ = std::move(*rv);
    }
    if (swa_scale_bytes > 0) {
        auto rks = KVStorageBuffer::allocate(swa_scale_bytes, device, p_heap, active_rs,
                                             cfg.storage_mode, "kv_swa_k_scales");
        if (!rks) return std::unexpected(rks.error());
        mgr->swa_k_scales_ = std::move(*rks);

        auto rvs = KVStorageBuffer::allocate(swa_scale_bytes, device, p_heap, active_rs,
                                             cfg.storage_mode, "kv_swa_v_scales");
        if (!rvs) return std::unexpected(rvs.error());
        mgr->swa_v_scales_ = std::move(*rvs);
    }
    {
        auto rsc = KVStorageBuffer::allocate(sconv_bytes, device, p_heap, active_rs,
                                             cfg.storage_mode, "kv_192_sconv_states");
        if (!rsc) return std::unexpected(rsc.error());
        mgr->sconv_states_ = std::move(*rsc);

        auto rar = KVStorageBuffer::allocate(attnres_bytes, device, p_heap, active_rs,
                                             cfg.storage_mode, "kv_attnres_prior_blocks");
        if (!rar) return std::unexpected(rar.error());
        mgr->attnres_states_ = std::move(*rar);
    }

    // Shared metadata buffers (seq_lens, radix_prefix_lens, KvPageMeta)
    {
        auto rsl = KVStorageBuffer::allocate(seq_u32_bytes, device, nullptr, active_rs,
                                             BufferStorageMode::Shared, "kv_seq_lens");
        if (!rsl) return std::unexpected(rsl.error());
        mgr->seq_lens_buf_ = std::move(*rsl);

        auto rrp = KVStorageBuffer::allocate(seq_u32_bytes, device, nullptr, active_rs,
                                             BufferStorageMode::Shared, "kv_radix_prefix_lens");
        if (!rrp) return std::unexpected(rrp.error());
        mgr->radix_prefix_lens_buf_ = std::move(*rrp);

        auto rm = KVStorageBuffer::allocate(meta_bytes, device, nullptr, active_rs,
                                            BufferStorageMode::Shared, "kv_page_meta");
        if (!rm) return std::unexpected(rm.error());
        mgr->kv_meta_buf_ = std::move(*rm);
    }

    // Static zero-spike prefill scratchpad (<= 350 MiB hard cap)
    {
        auto sp = PrefillScratchpad::create(cfg.prefill_scratchpad_bytes, device, active_rs, cfg.storage_mode);
        if (!sp) return std::unexpected(sp.error());
        mgr->scratchpad_ = std::move(*sp);
    }

    // Populate KvPageMeta verbatim matching include/octoling/ink5_gpu_defs.h
    KvPageMeta& m = mgr->kv_meta_;
    m.va_global_k_pool        = mgr->global_k_pool_.gpu_address();
    m.va_global_v_pool        = mgr->global_v_pool_.gpu_address();
    m.va_global_k_scales      = mgr->global_k_scales_.valid() ? mgr->global_k_scales_.gpu_address() : 0u;
    m.va_global_v_scales      = mgr->global_v_scales_.valid() ? mgr->global_v_scales_.gpu_address() : 0u;
    m.va_page_tables          = mgr->page_tables_.gpu_address();
    m.va_swa_k_rings          = mgr->swa_k_rings_.gpu_address();
    m.va_swa_v_rings          = mgr->swa_v_rings_.gpu_address();
    m.va_swa_k_scales         = mgr->swa_k_scales_.valid() ? mgr->swa_k_scales_.gpu_address() : 0u;
    m.va_swa_v_scales         = mgr->swa_v_scales_.valid() ? mgr->swa_v_scales_.gpu_address() : 0u;
    m.va_sconv_states         = mgr->sconv_states_.gpu_address();
    m.va_seq_lens             = mgr->seq_lens_buf_.gpu_address();
    m.va_radix_prefix_lens    = mgr->radix_prefix_lens_buf_.gpu_address();
    m.kv_format               = (cfg.format == KVFormat::T1_FP8K_INT8V)
                                    ? INK5_KV_FMT_T1_FP8K_INT8V
                                    : INK5_KV_FMT_BF16;
    m.page_tokens             = kKVPageTokens;
    m.swa_window              = kSwaWindowTokens;
    m.max_pages_per_seq       = cfg.max_pages_per_seq;
    m.page_stride_k_bytes     = static_cast<uint32_t>(kv_global_k_page_bytes(cfg.format));
    m.page_stride_v_bytes     = static_cast<uint32_t>(kv_global_v_page_bytes(cfg.format));
    m.scale_page_stride_bytes = static_cast<uint32_t>(kv_global_scale_page_bytes(cfg.format));
    m.sconv_seq_stride_bytes  = static_cast<uint32_t>(kSConvBytesPerSeq);

    if (mgr->kv_meta_buf_.host_ptr() != nullptr) {
        std::memcpy(mgr->kv_meta_buf_.host_ptr(), &mgr->kv_meta_, sizeof(KvPageMeta));
    }

    // Commit permanent residency set on GPU
    if (active_rs != nullptr && active_rs->valid()) {
        active_rs->commit();
        active_rs->request_residency();
    }

    // Initialize free block stack in reverse so allocations pop 0, 1, 2, ... sequentially
    mgr->block_refcounts_.assign(num_blocks, 0u);
    mgr->free_block_stack_.resize(num_blocks);
    for (uint32_t i = 0; i < num_blocks; ++i) {
        mgr->free_block_stack_[i] = static_cast<int32_t>(num_blocks - 1u - i);
    }

    mgr->seq_slots_.resize(cfg.max_seqs);
    for (uint32_t i = 0; i < cfg.max_seqs; ++i) {
        mgr->seq_slots_[i].slot_id = i;
        mgr->seq_slots_[i].active = false;
    }

    return mgr;
}

void KVCacheManager::write_page_table_entry_locked(
    uint32_t seq_slot, uint32_t logical_page, int32_t block_id) noexcept
{
    if (page_tables_.host_ptr() == nullptr) return;
    auto* base = static_cast<int32_t*>(page_tables_.host_ptr());
    const size_t seq_stride = size_t(kNumGlobalStreams) * size_t(cfg_.max_pages_per_seq);
    for (uint32_t s = 0; s < kNumGlobalStreams; ++s) {
        const size_t idx = size_t(seq_slot) * seq_stride + size_t(s) * size_t(cfg_.max_pages_per_seq) + logical_page;
        base[idx] = (block_id >= 0) ? block_to_stream_page(block_id, s) : -1;
    }
}

void KVCacheManager::sync_seq_meta_locked(uint32_t seq_slot) noexcept {
    if (seq_lens_buf_.host_ptr() != nullptr) {
        static_cast<uint32_t*>(seq_lens_buf_.host_ptr())[seq_slot] = seq_slots_[seq_slot].seq_len;
    }
    if (radix_prefix_lens_buf_.host_ptr() != nullptr) {
        static_cast<uint32_t*>(radix_prefix_lens_buf_.host_ptr())[seq_slot] = seq_slots_[seq_slot].radix_prefix_len;
    }
}

Result<int32_t> KVCacheManager::allocate_block_locked() {
    if (free_block_stack_.empty()) {
        return make_error(ErrorCode::OutOfMemory, "Global KV block pool exhausted");
    }
    const int32_t bid = free_block_stack_.back();
    free_block_stack_.pop_back();
    block_refcounts_[static_cast<size_t>(bid)] = 1u;
    return bid;
}

void KVCacheManager::release_block_locked(int32_t block_id) noexcept {
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_) {
        return;
    }
    uint32_t& rc = block_refcounts_[static_cast<size_t>(block_id)];
    if (rc == 0u) return;
    --rc;
    if (rc == 0u) {
        free_block_stack_.push_back(block_id);
    }
}

Result<uint32_t> KVCacheManager::acquire_sequence(uint64_t seq_id) {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t i = 0; i < cfg_.max_seqs; ++i) {
        if (!seq_slots_[i].active) {
            SequenceSlotInfo& slot = seq_slots_[i];
            slot.active = true;
            slot.seq_id = seq_id;
            slot.seq_len = 0;
            slot.radix_prefix_len = 0;
            slot.swa_write_pos = 0;
            slot.block_ids.clear();

            // Zero pinned SConv(192) and AttnRes prior-pass state for a clean fresh sequence
            if (auto* sc = sconv_state_ptr(i); sc != nullptr) {
                std::memset(sc, 0, kSConvBytesPerSeq);
            }
            if (auto* ar = attnres_state_ptr(i); ar != nullptr) {
                std::memset(ar, 0, kAttnResPriorPassBytes);
            }
            sync_seq_meta_locked(i);
            return i;
        }
    }
    return make_error(ErrorCode::OutOfMemory,
                      "All " + std::to_string(cfg_.max_seqs) + " pinned sequence slots are active");
}

Status KVCacheManager::release_sequence(uint32_t seq_slot) {
    std::lock_guard<std::mutex> lock(mu_);
    if (seq_slot >= cfg_.max_seqs || !seq_slots_[seq_slot].active) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or inactive sequence slot");
    }
    SequenceSlotInfo& slot = seq_slots_[seq_slot];
    for (uint32_t lp = 0; lp < slot.block_ids.size(); ++lp) {
        release_block_locked(slot.block_ids[lp]);
        write_page_table_entry_locked(seq_slot, lp, -1);
    }
    slot.block_ids.clear();
    slot.active = false;
    slot.seq_id = 0;
    slot.seq_len = 0;
    slot.radix_prefix_len = 0;
    slot.swa_write_pos = 0;
    sync_seq_meta_locked(seq_slot);
    return {};
}

Result<SequenceSlotInfo> KVCacheManager::sequence_info(uint32_t seq_slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (seq_slot >= cfg_.max_seqs || !seq_slots_[seq_slot].active) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or inactive sequence slot");
    }
    return seq_slots_[seq_slot];
}

Status KVCacheManager::ensure_capacity_for_tokens(uint32_t seq_slot, uint32_t target_seq_len) {
    std::lock_guard<std::mutex> lock(mu_);
    if (seq_slot >= cfg_.max_seqs || !seq_slots_[seq_slot].active) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or inactive sequence slot");
    }
    const uint64_t needed_pages_u64 = (static_cast<uint64_t>(target_seq_len) + kKVPageTokens - 1u) / kKVPageTokens;
    if (needed_pages_u64 > cfg_.max_pages_per_seq) {
        return make_error(ErrorCode::OutOfMemory,
                          "Requested pages exceed max_pages_per_seq (" +
                              std::to_string(cfg_.max_pages_per_seq) + ")");
    }
    const uint32_t needed_pages = static_cast<uint32_t>(needed_pages_u64);
    SequenceSlotInfo& slot = seq_slots_[seq_slot];
    if (needed_pages <= slot.block_ids.size()) {
        return {};
    }
    const size_t to_alloc = needed_pages - slot.block_ids.size();
    if (free_block_stack_.size() < to_alloc) {
        return make_error(ErrorCode::OutOfMemory,
                          "Insufficient free Global KV blocks for ensure_capacity_for_tokens");
    }
    while (slot.block_ids.size() < needed_pages) {
        auto bid = allocate_block_locked();
        if (!bid) return std::unexpected(bid.error());
        const uint32_t lp = static_cast<uint32_t>(slot.block_ids.size());
        slot.block_ids.push_back(*bid);
        write_page_table_entry_locked(seq_slot, lp, *bid);
    }
    return {};
}

Status KVCacheManager::attach_shared_prefix_blocks(
    uint32_t seq_slot,
    std::span<const int32_t> block_ids,
    uint32_t prefix_tokens)
{
    std::lock_guard<std::mutex> lock(mu_);
    if (seq_slot >= cfg_.max_seqs || !seq_slots_[seq_slot].active) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or inactive sequence slot");
    }
    if (block_ids.size() > cfg_.max_pages_per_seq) {
        return make_error(ErrorCode::InvalidArgument, "Shared prefix exceeds max_pages_per_seq");
    }
    for (int32_t bid : block_ids) {
        if (bid < 0 || static_cast<uint32_t>(bid) >= total_blocks_ ||
            block_refcounts_[static_cast<size_t>(bid)] == 0u) {
            return make_error(ErrorCode::InvalidArgument, "Invalid or unallocated block_id in shared prefix");
        }
    }

    SequenceSlotInfo& slot = seq_slots_[seq_slot];
    // Release any previously held pages on this slot
    for (uint32_t lp = 0; lp < slot.block_ids.size(); ++lp) {
        release_block_locked(slot.block_ids[lp]);
        write_page_table_entry_locked(seq_slot, lp, -1);
    }
    slot.block_ids.clear();
    slot.block_ids.reserve(block_ids.size());

    for (uint32_t lp = 0; lp < block_ids.size(); ++lp) {
        const int32_t bid = block_ids[lp];
        ++block_refcounts_[static_cast<size_t>(bid)];
        slot.block_ids.push_back(bid);
        write_page_table_entry_locked(seq_slot, lp, bid);
    }

    slot.seq_len = prefix_tokens;
    slot.radix_prefix_len = prefix_tokens;
    slot.swa_write_pos = prefix_tokens % kSwaWindowTokens;
    sync_seq_meta_locked(seq_slot);
    return {};
}

Result<int32_t> KVCacheManager::cow_block_if_shared(uint32_t seq_slot, uint32_t logical_page_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    if (seq_slot >= cfg_.max_seqs || !seq_slots_[seq_slot].active) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or inactive sequence slot");
    }
    SequenceSlotInfo& slot = seq_slots_[seq_slot];
    if (logical_page_idx >= slot.block_ids.size()) {
        return make_error(ErrorCode::InvalidArgument, "logical_page_idx out of range");
    }
    const int32_t old_bid = slot.block_ids[logical_page_idx];
    if (block_refcounts_[static_cast<size_t>(old_bid)] <= 1u) {
        return old_bid; // Already exclusively owned
    }

    auto new_bid_res = allocate_block_locked();
    if (!new_bid_res) return std::unexpected(new_bid_res.error());
    const int32_t new_bid = *new_bid_res;

    // Copy K/V payload + T1 scale slabs into the private block
    if (global_k_pool_.host_ptr() != nullptr) {
        std::memcpy(global_k_block_ptr(new_bid), global_k_block_ptr(old_bid),
                    kv_global_k_block_bytes(cfg_.format));
    }
    if (global_v_pool_.host_ptr() != nullptr) {
        std::memcpy(global_v_block_ptr(new_bid), global_v_block_ptr(old_bid),
                    kv_global_v_block_bytes(cfg_.format));
    }
    if (cfg_.format == KVFormat::T1_FP8K_INT8V) {
        const size_t sb = kv_global_scale_block_bytes(cfg_.format);
        if (global_k_scales_.host_ptr() != nullptr) {
            std::memcpy(global_k_scale_block_ptr(new_bid), global_k_scale_block_ptr(old_bid), sb);
        }
        if (global_v_scales_.host_ptr() != nullptr) {
            std::memcpy(global_v_scale_block_ptr(new_bid), global_v_scale_block_ptr(old_bid), sb);
        }
    }

    release_block_locked(old_bid);
    slot.block_ids[logical_page_idx] = new_bid;
    write_page_table_entry_locked(seq_slot, logical_page_idx, new_bid);
    return new_bid;
}

Status KVCacheManager::advance_seq_len(uint32_t seq_slot, uint32_t new_tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    if (seq_slot >= cfg_.max_seqs || !seq_slots_[seq_slot].active) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or inactive sequence slot");
    }
    SequenceSlotInfo& slot = seq_slots_[seq_slot];
    const uint64_t next_len = static_cast<uint64_t>(slot.seq_len) + new_tokens;
    if (next_len > static_cast<uint64_t>(cfg_.max_pages_per_seq) * kKVPageTokens) {
        return make_error(ErrorCode::OutOfMemory, "Sequence length exceeds configured KV capacity");
    }
    slot.seq_len = static_cast<uint32_t>(next_len);
    slot.swa_write_pos = slot.seq_len % kSwaWindowTokens;
    sync_seq_meta_locked(seq_slot);
    return {};
}

Status KVCacheManager::set_seq_len(uint32_t seq_slot, uint32_t seq_len, uint32_t radix_prefix_len) {
    std::lock_guard<std::mutex> lock(mu_);
    if (seq_slot >= cfg_.max_seqs || !seq_slots_[seq_slot].active) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or inactive sequence slot");
    }
    if (static_cast<uint64_t>(seq_len) > static_cast<uint64_t>(cfg_.max_pages_per_seq) * kKVPageTokens) {
        return make_error(ErrorCode::OutOfMemory, "set_seq_len exceeds configured KV capacity");
    }
    SequenceSlotInfo& slot = seq_slots_[seq_slot];
    slot.seq_len = seq_len;
    slot.radix_prefix_len = std::min(radix_prefix_len, seq_len);
    slot.swa_write_pos = seq_len % kSwaWindowTokens;
    sync_seq_meta_locked(seq_slot);
    return {};
}

Result<int32_t> KVCacheManager::allocate_block() {
    std::lock_guard<std::mutex> lock(mu_);
    return allocate_block_locked();
}

Status KVCacheManager::retain_block(int32_t block_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_ ||
        block_refcounts_[static_cast<size_t>(block_id)] == 0u) {
        return make_error(ErrorCode::InvalidArgument, "Cannot retain unallocated block_id");
    }
    ++block_refcounts_[static_cast<size_t>(block_id)];
    return {};
}

Status KVCacheManager::release_block(int32_t block_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_ ||
        block_refcounts_[static_cast<size_t>(block_id)] == 0u) {
        return make_error(ErrorCode::InvalidArgument, "Cannot release unallocated block_id");
    }
    release_block_locked(block_id);
    return {};
}

uint32_t KVCacheManager::block_refcount(int32_t block_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_) {
        return 0u;
    }
    return block_refcounts_[static_cast<size_t>(block_id)];
}

uint32_t KVCacheManager::free_blocks() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<uint32_t>(free_block_stack_.size());
}

uint32_t KVCacheManager::used_blocks() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return total_blocks_ - static_cast<uint32_t>(free_block_stack_.size());
}

GPUAddress KVCacheManager::attnres_prior_blocks_va(uint32_t seq_slot) const noexcept {
    if (seq_slot >= cfg_.max_seqs || !attnres_states_.valid()) return 0;
    return attnres_states_.gpu_address() + size_t(seq_slot) * kAttnResPriorPassStride;
}

uint8_t* KVCacheManager::global_k_block_ptr(int32_t block_id) noexcept {
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_ || !global_k_pool_.host_ptr()) {
        return nullptr;
    }
    return static_cast<uint8_t*>(global_k_pool_.host_ptr()) + global_k_block_offset(block_id);
}

uint8_t* KVCacheManager::global_v_block_ptr(int32_t block_id) noexcept {
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_ || !global_v_pool_.host_ptr()) {
        return nullptr;
    }
    return static_cast<uint8_t*>(global_v_pool_.host_ptr()) + global_v_block_offset(block_id);
}

uint8_t* KVCacheManager::global_k_scale_block_ptr(int32_t block_id) noexcept {
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_ || !global_k_scales_.host_ptr()) {
        return nullptr;
    }
    return static_cast<uint8_t*>(global_k_scales_.host_ptr()) + global_scale_block_offset(block_id);
}

uint8_t* KVCacheManager::global_v_scale_block_ptr(int32_t block_id) noexcept {
    if (block_id < 0 || static_cast<uint32_t>(block_id) >= total_blocks_ || !global_v_scales_.host_ptr()) {
        return nullptr;
    }
    return static_cast<uint8_t*>(global_v_scales_.host_ptr()) + global_scale_block_offset(block_id);
}

const uint8_t* KVCacheManager::global_k_block_ptr(int32_t block_id) const noexcept {
    return const_cast<KVCacheManager*>(this)->global_k_block_ptr(block_id);
}
const uint8_t* KVCacheManager::global_v_block_ptr(int32_t block_id) const noexcept {
    return const_cast<KVCacheManager*>(this)->global_v_block_ptr(block_id);
}
const uint8_t* KVCacheManager::global_k_scale_block_ptr(int32_t block_id) const noexcept {
    return const_cast<KVCacheManager*>(this)->global_k_scale_block_ptr(block_id);
}
const uint8_t* KVCacheManager::global_v_scale_block_ptr(int32_t block_id) const noexcept {
    return const_cast<KVCacheManager*>(this)->global_v_scale_block_ptr(block_id);
}

uint8_t* KVCacheManager::swa_k_ring_ptr(uint32_t seq_slot) noexcept {
    if (seq_slot >= cfg_.max_seqs || !swa_k_rings_.host_ptr()) return nullptr;
    return static_cast<uint8_t*>(swa_k_rings_.host_ptr()) +
           size_t(seq_slot) * kv_swa_plane_bytes_per_seq(cfg_.format);
}

uint8_t* KVCacheManager::swa_v_ring_ptr(uint32_t seq_slot) noexcept {
    if (seq_slot >= cfg_.max_seqs || !swa_v_rings_.host_ptr()) return nullptr;
    return static_cast<uint8_t*>(swa_v_rings_.host_ptr()) +
           size_t(seq_slot) * kv_swa_plane_bytes_per_seq(cfg_.format);
}

uint8_t* KVCacheManager::swa_k_scale_ptr(uint32_t seq_slot) noexcept {
    if (seq_slot >= cfg_.max_seqs || !swa_k_scales_.host_ptr()) return nullptr;
    return static_cast<uint8_t*>(swa_k_scales_.host_ptr()) +
           size_t(seq_slot) * kv_swa_scale_plane_bytes_per_seq(cfg_.format);
}

uint8_t* KVCacheManager::swa_v_scale_ptr(uint32_t seq_slot) noexcept {
    if (seq_slot >= cfg_.max_seqs || !swa_v_scales_.host_ptr()) return nullptr;
    return static_cast<uint8_t*>(swa_v_scales_.host_ptr()) +
           size_t(seq_slot) * kv_swa_scale_plane_bytes_per_seq(cfg_.format);
}

uint8_t* KVCacheManager::sconv_state_ptr(uint32_t seq_slot) noexcept {
    if (seq_slot >= cfg_.max_seqs || !sconv_states_.host_ptr()) return nullptr;
    return static_cast<uint8_t*>(sconv_states_.host_ptr()) + size_t(seq_slot) * kSConvBytesPerSeq;
}

float* KVCacheManager::attnres_state_ptr(uint32_t seq_slot) noexcept {
    if (seq_slot >= cfg_.max_seqs || !attnres_states_.host_ptr()) return nullptr;
    return reinterpret_cast<float*>(
        static_cast<uint8_t*>(attnres_states_.host_ptr()) + size_t(seq_slot) * kAttnResPriorPassStride);
}

int32_t* KVCacheManager::page_table_ptr(uint32_t seq_slot, uint32_t global_stream) noexcept {
    if (seq_slot >= cfg_.max_seqs || global_stream >= kNumGlobalStreams || !page_tables_.host_ptr()) {
        return nullptr;
    }
    auto* base = static_cast<int32_t*>(page_tables_.host_ptr());
    const size_t seq_stride = size_t(kNumGlobalStreams) * size_t(cfg_.max_pages_per_seq);
    return base + size_t(seq_slot) * seq_stride + size_t(global_stream) * size_t(cfg_.max_pages_per_seq);
}

const uint8_t* KVCacheManager::swa_k_ring_ptr(uint32_t seq_slot) const noexcept {
    return const_cast<KVCacheManager*>(this)->swa_k_ring_ptr(seq_slot);
}
const uint8_t* KVCacheManager::swa_v_ring_ptr(uint32_t seq_slot) const noexcept {
    return const_cast<KVCacheManager*>(this)->swa_v_ring_ptr(seq_slot);
}
const uint8_t* KVCacheManager::swa_k_scale_ptr(uint32_t seq_slot) const noexcept {
    return const_cast<KVCacheManager*>(this)->swa_k_scale_ptr(seq_slot);
}
const uint8_t* KVCacheManager::swa_v_scale_ptr(uint32_t seq_slot) const noexcept {
    return const_cast<KVCacheManager*>(this)->swa_v_scale_ptr(seq_slot);
}
const uint8_t* KVCacheManager::sconv_state_ptr(uint32_t seq_slot) const noexcept {
    return const_cast<KVCacheManager*>(this)->sconv_state_ptr(seq_slot);
}
const float* KVCacheManager::attnres_state_ptr(uint32_t seq_slot) const noexcept {
    return const_cast<KVCacheManager*>(this)->attnres_state_ptr(seq_slot);
}
const int32_t* KVCacheManager::page_table_ptr(uint32_t seq_slot, uint32_t global_stream) const noexcept {
    return const_cast<KVCacheManager*>(this)->page_table_ptr(seq_slot, global_stream);
}

KVCacheMemoryReport KVCacheManager::memory_report() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    KVCacheMemoryReport rep;
    rep.format = cfg_.format;
    rep.total_global_blocks = total_blocks_;
    rep.free_global_blocks = static_cast<uint32_t>(free_block_stack_.size());
    rep.used_global_blocks = total_blocks_ - rep.free_global_blocks;
    rep.max_seqs = cfg_.max_seqs;
    for (const auto& s : seq_slots_) {
        if (s.active) ++rep.active_seqs;
    }
    rep.global_k_pool_bytes = global_k_pool_.byte_size();
    rep.global_v_pool_bytes = global_v_pool_.byte_size();
    rep.global_k_scale_bytes = global_k_scales_.byte_size();
    rep.global_v_scale_bytes = global_v_scales_.byte_size();
    rep.page_tables_bytes = page_tables_.byte_size();
    rep.swa_rings_total_bytes = swa_k_rings_.byte_size() + swa_v_rings_.byte_size();
    rep.swa_scales_total_bytes = swa_k_scales_.byte_size() + swa_v_scales_.byte_size();
    rep.sconv_total_bytes = sconv_states_.byte_size();
    rep.attnres_total_bytes = attnres_states_.byte_size();
    rep.scratchpad_bytes = scratchpad_.capacity_bytes();
    rep.total_allocated_bytes =
        rep.global_k_pool_bytes + rep.global_v_pool_bytes +
        rep.global_k_scale_bytes + rep.global_v_scale_bytes +
        rep.page_tables_bytes + rep.swa_rings_total_bytes +
        rep.swa_scales_total_bytes + rep.sconv_total_bytes +
        rep.attnres_total_bytes + rep.scratchpad_bytes +
        seq_lens_buf_.byte_size() + radix_prefix_lens_buf_.byte_size() +
        kv_meta_buf_.byte_size();
    return rep;
}

} // namespace octoling
