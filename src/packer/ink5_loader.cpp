#include "octoling/ink5_loader.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fmt/format.h>

namespace octoling {

// =============================================================================
// Default Inkling 2 Mini Ground-Truth Configuration
// =============================================================================
Ink5ModelConfig Ink5ModelConfig::default_inkling2_mini() noexcept {
    Ink5ModelConfig cfg{};
    cfg.hidden_size               = INK5_D_MODEL;
    cfg.num_physical_layers       = INK5_N_PHYSICAL_LAYERS;
    cfg.num_logical_visits        = INK5_N_LOGICAL_VISITS;
    cfg.core_start                = INK5_CORE_START;
    cfg.core_end                  = INK5_CORE_END;
    cfg.num_passes                = INK5_DEFAULT_PASSES;
    cfg.gate_rank                 = INK5_GATE_RANK;
    cfg.vocab_size                = INK5_VOCAB_SIZE;
    cfg.unpadded_vocab_size       = INK5_UNPADDED_VOCAB;
    cfg.padded_lm_head_vocab      = INK5_PADDED_LM_HEAD_VOCAB;
    cfg.num_attention_heads       = INK5_N_HEADS;
    cfg.num_kv_heads              = INK5_N_KV_HEADS;
    cfg.head_dim                  = INK5_HEAD_DIM;
    cfg.d_rel                     = INK5_D_REL;
    cfg.rel_extent                = INK5_REL_EXTENT;
    cfg.sliding_window_size       = INK5_SWA_WINDOW;

    cfg.sconv_kernel_size         = INK5_SCONV_K;
    cfg.n_layers_per_attn_res_blk = INK5_ATTNRES_BLOCK_LAYERS;
    cfg.n_routed_experts          = INK5_N_EXPERTS;
    cfg.num_experts_per_tok       = INK5_TOP_K;
    cfg.intermediate_size         = INK5_D_FF;
    cfg.nvfp4_layer_end           = INK5_NVFP4_LAYER_END;
    cfg.local_layer_mask          = INK5_LOCAL_LAYER_MASK;
    cfg.global_layer_mask         = INK5_GLOBAL_LAYER_MASK;
    cfg.model_max_length          = ModelConfig::max_seq_len;
    cfg.log_scaling_n_floor       = INK5_LOG_SCALING_N_FLOOR;
    cfg.eos_token_id              = INK5_EOS_TOKEN_ID;
    cfg.pad_token_id              = INK5_PAD_TOKEN_ID;
    cfg.image_token_id            = INK5_IMAGE_TOKEN_ID;
    cfg.special_token_start       = INK5_SPECIAL_VOCAB_START;
    cfg.special_token_count       = INK5_SPECIAL_VOCAB_COUNT;
    cfg.model_flags               = (1u << 0) | (1u << 1) | (1u << 2); // value_norm_no_gamma | attn_res_norm_values | use_gate_bias

    cfg.rms_norm_eps              = INK5_RMS_NORM_EPS;
    cfg.qk_l2_clip_threshold      = INK5_QK_L2_CLIP_THRESH;
    cfg.rel_l2_clip_threshold     = INK5_REL_L2_CLIP_THRESH;
    cfg.log_scaling_alpha         = INK5_LOG_SCALING_ALPHA;
    cfg.final_logit_softcapping   = INK5_FINAL_LOGIT_SOFTCAP;
    cfg.mlp_gate_softcap          = INK5_MLP_GATE_SOFTCAP;
    cfg.mlp_up_softcap            = INK5_MLP_UP_SOFTCAP;
    cfg.route_scale               = INK5_ROUTE_SCALE;
    cfg.nvfp4_outer_scale_denom   = INK5_NVFP4_OUTER_DENOM;
    cfg.mtp_rope_theta            = INK5_MTP_ROPE_THETA;
    cfg.vision_layer_norm_eps     = VisionConfig::layer_norm_eps;
    cfg._reserved_f32             = 0.0f;

    cfg.mtp_num_layers            = INK5_MTP_N_LAYERS;
    cfg.mtp_intermediate_size     = INK5_MTP_D_FF;
    cfg.mtp_block_size            = INK5_MTP_BLOCK_SIZE;
    cfg.mtp_markov_rank           = INK5_MTP_MARKOV_RANK;
    cfg.mtp_local_layer_mask      = INK5_MTP_LOCAL_MASK;
    cfg.mtp_sliding_window_size   = INK5_SWA_WINDOW;
    cfg.mtp_target_layer_ids[0]   = 5;
    cfg.mtp_target_layer_ids[1]   = 23;
    cfg.mtp_target_layer_ids[2]   = 41;
    cfg.mtp_target_layer_ids[3]   = 48;
    cfg.mtp_tap_index_mode        = 1; // Verified ground truth (#50): post-{V4,V22,V40} + post-final-norm(48)
    cfg.mtp_top_k_head_vocab      = 0;

    cfg.vision_num_layers         = VisionConfig::n_layers;
    cfg.vision_hidden_size        = VisionConfig::hidden_size;
    cfg.vision_num_heads          = VisionConfig::n_heads;
    cfg.vision_native_patch_size  = VisionConfig::native_patch_size;
    cfg.vision_adapter_merge_size = VisionConfig::adapter_merge_size;
    cfg.vision_proj_hidden_dim    = VisionConfig::projection_hidden_dim;
    cfg.vision_posemb_grid_size   = VisionConfig::posemb_grid_size;
    cfg.vision_temporal_patch_size = 2;
    return cfg;
}

// =============================================================================
// CRC-64/XZ (ECMA-182 Reflected Polynomial 0xC96C5795D7870F42)
// Standard check vector: crc64_xz("123456789", 9) == 0x995DC9BBDF1939FAULL
// =============================================================================
namespace {

constexpr std::array<uint64_t, 256> make_crc64_xz_table() noexcept {
    std::array<uint64_t, 256> tbl{};
    constexpr uint64_t kPoly = 0xC96C5795D7870F42ULL;
    for (uint64_t i = 0; i < 256; ++i) {
        uint64_t c = i;
        for (int b = 0; b < 8; ++b) {
            if (c & 1ULL) {
                c = (c >> 1) ^ kPoly;
            } else {
                c >>= 1;
            }
        }
        tbl[static_cast<size_t>(i)] = c;
    }
    return tbl;
}

inline constexpr std::array<uint64_t, 256> kCrc64Table = make_crc64_xz_table();

// Self-contained FIPS 180-4 SHA-256
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4 + 0]) << 24) |
               (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8)  |
               (uint32_t(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1    = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch    = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0    = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

Result<std::vector<uint8_t>> read_entire_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return make_error(ErrorCode::IoError, fmt::format("Failed to open '{}'", path));
    }
    const auto sz = ifs.tellg();
    if (sz < 0) {
        return make_error(ErrorCode::IoError, fmt::format("Failed to stat '{}'", path));
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        return make_error(ErrorCode::IoError, fmt::format("Failed to read '{}'", path));
    }
    return buf;
}

} // namespace

uint64_t crc64_xz(const void* data, size_t len, uint64_t seed) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) {
        crc = kCrc64Table[static_cast<size_t>((crc ^ p[i]) & 0xFFu)] ^ (crc >> 8);
    }
    return ~crc;
}

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const auto* p = static_cast<const uint8_t*>(data);
    size_t offset = 0;
    while (offset + 64 <= len) {
        sha256_transform(state, p + offset);
        offset += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = len - offset;
    if (rem > 0) {
        std::memcpy(tail, p + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    sha256_transform(state, tail);
    if (pad_len == 128) {
        sha256_transform(state, tail + 64);
    }
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8)  & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
    return out;
}

// =============================================================================
// Scalar Numeric Conversions (BF16, FP16, FP8 E4M3FN, UE8M0, FP4 E2M1)
// =============================================================================
float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    return std::bit_cast<float>(u);
}

uint16_t f32_to_bf16(float val) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(val);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb; // Round-to-nearest-even
    return static_cast<uint16_t>(u >> 16);
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(f_bits);
}

uint16_t f32_to_f16(float val) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(val);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | ((abs_u > 0x7F800000u) ? 0x0200u : 0u));
    }
    if (abs_u >= 0x47800000u) {
        // Overflow -> clamp to finite max FP16 (65504.0) to avoid Inf scales
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (abs_u < 0x38800000u) {
        // Subnormal or underflow to zero
        if (abs_u < 0x33000000u) {
            return sign;
        }
        const uint32_t exp = abs_u >> 23;
        const uint32_t shift = 113u - exp;
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift + 12u);
        uint32_t sub = mant >> (shift + 13u);
        const uint32_t rem = mant & ((1u << (shift + 13u)) - 1u);
        if (rem > round_bit || (rem == round_bit && (sub & 1u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = (abs_u >> 13) & 0x03FFu;
    const uint32_t rem = abs_u & 0x1FFFu;
    uint32_t res = exp | mant;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        ++res;
    }
    return static_cast<uint16_t>(sign | res);
}

float fp8_e4m3fn_to_f32(uint8_t b) noexcept {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float v = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f)) // (m/8) * 2^-6
                        : ((1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, static_cast<int>(e) - 7));
    return s ? -v : v;
}

float ue8m0_to_f32(uint8_t b) noexcept {
    if (b == 255u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (b == 0u) {
        return std::ldexp(1.0f, -127);
    }
    const uint32_t f_bits = static_cast<uint32_t>(b) << 23;
    return std::bit_cast<float>(f_bits);
}

float fp4_e2m1_to_f32(uint8_t nibble) noexcept {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nibble & 0xFu];
}

// =============================================================================
// Ink5Loader Implementation
// =============================================================================
Ink5Loader::~Ink5Loader() {
    close();
}

Ink5Loader::Ink5Loader(Ink5Loader&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      mapped_base_(other.mapped_base_),
      mapped_bytes_(other.mapped_bytes_),
      header_(other.header_),
      arenas_(other.arenas_),
      records_(std::move(other.records_)),
      record_index_(std::move(other.record_index_)) {
    other.fd_           = -1;
    other.mapped_base_  = nullptr;
    other.mapped_bytes_ = 0;
    other.arenas_       = {};
}

Ink5Loader& Ink5Loader::operator=(Ink5Loader&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    close();
    path_         = std::move(other.path_);
    fd_           = other.fd_;
    mapped_base_  = other.mapped_base_;
    mapped_bytes_ = other.mapped_bytes_;
    header_       = other.header_;
    arenas_       = other.arenas_;
    records_      = std::move(other.records_);
    record_index_ = std::move(other.record_index_);
    other.fd_           = -1;
    other.mapped_base_  = nullptr;
    other.mapped_bytes_ = 0;
    other.arenas_       = {};
    return *this;
}

void Ink5Loader::close() noexcept {
    for (auto& a : arenas_) {
        if (a.mlocked && a.host_ptr != nullptr && a.byte_length > 0) {
            ::munlock(a.host_ptr, static_cast<size_t>(a.byte_length));
        }
        a = {};
    }
    if (mapped_base_ != nullptr && mapped_bytes_ > 0) {
        ::munmap(mapped_base_, mapped_bytes_);
        mapped_base_  = nullptr;
        mapped_bytes_ = 0;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    records_.clear();
    record_index_.clear();
}

Result<Ink5Loader> Ink5Loader::open(const std::string& path, const Ink5LoadOptions& opts) {
    Ink5Loader loader;
    loader.path_ = path;

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return make_error(ErrorCode::IoError,
            fmt::format("Ink5Loader::open failed for '{}': {}", path, std::strerror(errno)));
    }
    loader.fd_ = fd;

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        return make_error(ErrorCode::IoError,
            fmt::format("Ink5Loader::open fstat failed for '{}': {}", path, std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("Ink5 file '{}' is not a regular file with non-negative size", path));
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_size < kInk5HeaderPageBytes + kInk5ManifestBytes) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("Ink5 file '{}' too small ({} B < {} B)",
                        path, file_size, kInk5HeaderPageBytes + kInk5ManifestBytes));
    }
    if (!is_aligned(static_cast<size_t>(file_size), kPageSize)) {
        return make_error(ErrorCode::AlignmentError,
            fmt::format("Ink5 file '{}' size {} B is not 16 KiB-aligned", path, file_size));
    }

    void* mapped = ::mmap(nullptr, static_cast<size_t>(file_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        return make_error(ErrorCode::IoError,
            fmt::format("Ink5Loader::open mmap failed for '{}': {}", path, std::strerror(errno)));
    }
    loader.mapped_base_  = static_cast<uint8_t*>(mapped);
    loader.mapped_bytes_ = static_cast<size_t>(file_size);

    if ((reinterpret_cast<uintptr_t>(loader.mapped_base_) & (kPageSize - 1)) != 0) {
        return make_error(ErrorCode::AlignmentError,
            "mmap base address is not 16 KiB-aligned");
    }

    std::memcpy(&loader.header_, loader.mapped_base_, sizeof(Ink5FileHeader));
    const auto& hdr = loader.header_;

    if (std::memcmp(hdr.magic, "INK5", 4) != 0) {
        return make_error(ErrorCode::InvalidArgument, "Invalid .ink5 magic bytes");
    }
    if (hdr.format_version != INK5_FORMAT_VERSION) {
        return make_error(ErrorCode::Unsupported,
            fmt::format("Unsupported .ink5 version {}", hdr.format_version));
    }
    if (hdr.header_bytes != sizeof(Ink5FileHeader) || hdr.page_size != INK5_PAGE_BYTES) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("Invalid .ink5 header_bytes={} or page_size={}", hdr.header_bytes, hdr.page_size));
    }
    if (hdr.total_file_bytes != file_size) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("Header total_file_bytes ({}) != actual file size ({})", hdr.total_file_bytes, file_size));
    }
    if (hdr.manifest_file_offset != kInk5HeaderPageBytes ||
        hdr.manifest_record_stride != sizeof(Ink5TensorRecord) ||
        hdr.manifest_file_offset > file_size ||
        hdr.manifest_byte_length > file_size - hdr.manifest_file_offset ||
        hdr.manifest_record_count > hdr.manifest_byte_length / sizeof(Ink5TensorRecord)) {
        return make_error(ErrorCode::InvalidArgument, "Corrupt .ink5 manifest bounds");
    }

    if (opts.verify_crc) {
        Ink5FileHeader zeroed = hdr;
        zeroed.header_crc64 = 0;
        const uint64_t calc_hcrc = crc64_xz(&zeroed, sizeof(Ink5FileHeader));
        if (calc_hcrc != hdr.header_crc64) {
            return make_error(ErrorCode::InvalidArgument,
                fmt::format("Header CRC-64 mismatch: expected 0x{:016x}, got 0x{:016x}",
                            hdr.header_crc64, calc_hcrc));
        }
        const uint64_t calc_mcrc = crc64_xz(
            loader.mapped_base_ + hdr.manifest_file_offset,
            static_cast<size_t>(hdr.manifest_byte_length));
        if (calc_mcrc != hdr.manifest_crc64) {
            return make_error(ErrorCode::InvalidArgument,
                fmt::format("Manifest CRC-64 mismatch: expected 0x{:016x}, got 0x{:016x}",
                            hdr.manifest_crc64, calc_mcrc));
        }
    }

    // Validate and bind Arena views
    for (uint32_t i = 0; i < INK5_MAX_ARENAS; ++i) {
        const auto& ae = hdr.arenas[i];
        if ((ae.flags & INK5_ARENA_FLAG_PRESENT) == 0) {
            continue;
        }
        if (ae.arena_id != i) {
            return make_error(ErrorCode::InvalidArgument,
                fmt::format("Arena slot {} has mismatched arena_id {}", i, ae.arena_id));
        }
        if (!is_aligned(static_cast<size_t>(ae.file_offset), kPageSize) ||
            !is_aligned(static_cast<size_t>(ae.byte_length), kPageSize) ||
            ae.file_offset > file_size ||
            ae.byte_length > file_size - ae.file_offset) {
            return make_error(ErrorCode::AlignmentError,
                fmt::format("Arena {} offset 0x{:x} / length {} fails 16 KiB or EOF checks",
                            i, ae.file_offset, ae.byte_length));
        }
        Ink5ArenaView view{};
        view.arena_id             = i;
        view.host_ptr             = loader.mapped_base_ + ae.file_offset;
        view.file_offset          = ae.file_offset;
        view.byte_length          = ae.byte_length;
        view.payload_bytes        = ae.payload_bytes;
        view.prelude_prefix_bytes = ae.prelude_prefix_bytes;
        view.flags                = ae.flags;
        view.present              = true;
        loader.arenas_[i]         = view;
    }

    // Load Manifest records and build fast lookup index
    loader.records_.resize(hdr.manifest_record_count);
    if (hdr.manifest_record_count > 0) {
        std::memcpy(loader.records_.data(),
                    loader.mapped_base_ + hdr.manifest_file_offset,
                    hdr.manifest_record_count * sizeof(Ink5TensorRecord));
    }
    loader.record_index_.reserve(loader.records_.size());
    for (size_t i = 0; i < loader.records_.size(); ++i) {
        const auto& rec = loader.records_[i];
        const void* nul_ptr = std::memchr(rec.name, '\0', sizeof(rec.name));
        if (nul_ptr == nullptr) {
            return make_error(ErrorCode::InvalidArgument,
                fmt::format("Tensor record {} has non-NUL-terminated name", i));
        }
        const std::string_view rec_name(rec.name, static_cast<size_t>(
            static_cast<const char*>(nul_ptr) - rec.name));
        if (rec.arena_id >= INK5_MAX_ARENAS || !loader.arenas_[rec.arena_id].present) {
            return make_error(ErrorCode::InvalidArgument,
                fmt::format("Tensor record '{}' references missing arena {}", rec_name, rec.arena_id));
        }
        const uint64_t arena_len = loader.arenas_[rec.arena_id].byte_length;
        if (!is_aligned(static_cast<size_t>(rec.arena_offset), kCachelineSize) ||
            rec.arena_offset > arena_len ||
            rec.byte_size > arena_len - rec.arena_offset) {
            return make_error(ErrorCode::AlignmentError,
                fmt::format("Tensor record '{}' fails 128 B alignment or arena bounds", rec_name));
        }
        loader.record_index_.emplace(rec_name, i);
    }

    // mlock Arena 0 with graceful fallback if RLIMIT_MEMLOCK is insufficient
    if (opts.mlock_arena0 && loader.arenas_[INK5_ARENA_0_CONTROL_DENSE].present) {
        auto& a0 = loader.arenas_[INK5_ARENA_0_CONTROL_DENSE];
        if (::mlock(a0.host_ptr, static_cast<size_t>(a0.byte_length)) == 0) {
            a0.mlocked = true;
        } else {
            a0.mlocked = false; // Graceful fallback; runtime continues without hard failure
        }
    }

    if (opts.advisory_prelude_first) {
        (void)loader.advise_prelude_willneed();
    }

    if (opts.verify_arena_crcs) {
        if (auto st_crc = loader.verify_arena_crcs(); !st_crc) {
            return std::unexpected(st_crc.error());
        }
    }

    if (!opts.expected_config_dir.empty()) {
        if (auto st_sha = loader.verify_config_sha256(opts.expected_config_dir); !st_sha) {
            return std::unexpected(st_sha.error());
        }
    }

    return loader;
}

const Ink5TensorRecord* Ink5Loader::find_record(std::string_view name) const noexcept {
    const auto it = record_index_.find(name);
    if (it == record_index_.end()) {
        return nullptr;
    }
    return &records_[it->second];
}

const uint8_t* Ink5Loader::tensor_host_ptr(const Ink5TensorRecord& rec) const noexcept {
    if (rec.arena_id >= INK5_MAX_ARENAS || !arenas_[rec.arena_id].present) {
        return nullptr;
    }
    return arenas_[rec.arena_id].host_ptr + rec.arena_offset;
}

Status Ink5Loader::advise_prelude_willneed() const noexcept {
    if (!is_open()) {
        return make_error(ErrorCode::InvalidArgument, "Ink5Loader is not open");
    }
    for (uint32_t aid : {uint32_t(INK5_ARENA_0_CONTROL_DENSE), uint32_t(INK5_ARENA_1_MOE_EXPERTS)}) {
        const auto& a = arenas_[aid];
        if (a.present && a.prelude_prefix_bytes > 0) {
            const size_t len = static_cast<size_t>(std::min(a.prelude_prefix_bytes, a.byte_length));
            ::madvise(const_cast<uint8_t*>(a.host_ptr), len, MADV_WILLNEED);
        }
    }
    return {};
}

Status Ink5Loader::advise_full_willneed() const noexcept {
    if (!is_open()) {
        return make_error(ErrorCode::InvalidArgument, "Ink5Loader is not open");
    }
    ::madvise(mapped_base_, mapped_bytes_, MADV_WILLNEED);
    return {};
}

Status Ink5Loader::verify_arena_crcs() const noexcept {
    if (!is_open()) {
        return make_error(ErrorCode::InvalidArgument, "Ink5Loader is not open");
    }
    for (uint32_t i = 0; i < INK5_MAX_ARENAS; ++i) {
        const auto& ae = header_.arenas[i];
        if ((ae.flags & INK5_ARENA_FLAG_PRESENT) == 0 || ae.crc64 == 0) {
            continue;
        }
        const uint64_t calc = crc64_xz(arenas_[i].host_ptr, static_cast<size_t>(ae.byte_length));
        if (calc != ae.crc64) {
            return make_error(ErrorCode::InvalidArgument,
                fmt::format("Arena {} CRC-64 mismatch: expected 0x{:016x}, got 0x{:016x}",
                            i, ae.crc64, calc));
        }
    }
    return {};
}

Status Ink5Loader::verify_config_sha256(const std::string& model_dir) const {
    auto cfg_bytes = read_entire_file_bytes(model_dir + "/config.json");
    if (!cfg_bytes) return std::unexpected(cfg_bytes.error());
    auto hq_bytes = read_entire_file_bytes(model_dir + "/hf_quant_config.json");
    std::vector<uint8_t> combined = std::move(*cfg_bytes);
    if (hq_bytes) {
        combined.insert(combined.end(), hq_bytes->begin(), hq_bytes->end());
    }
    const auto digest = sha256_bytes(combined.data(), combined.size());
    if (std::memcmp(digest.data(), header_.config_sha256, 32) != 0) {
        return make_error(ErrorCode::InvalidArgument,
            "config_sha256 mismatch between .ink5 header and model_dir");
    }
    return {};
}

// =============================================================================
// GPU VA Descriptor Resolution (48 Visits + Varloop N in [1..10] + Global/DSpark)
// =============================================================================
namespace {

Result<GPUAddress> resolve_required_va(
    const Ink5Loader& loader,
    const std::array<GPUAddress, 4>& bases,
    std::string_view name)
{
    const Ink5TensorRecord* rec = loader.find_record(name);
    if (rec == nullptr) {
        return make_error(ErrorCode::NotFound,
            fmt::format("Missing required .ink5 tensor record '{}'", name));
    }
    if (rec->arena_id >= bases.size() || bases[rec->arena_id] == 0) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("Arena {} GPU base address is 0 for tensor '{}'", rec->arena_id, name));
    }
    return bases[rec->arena_id] + rec->arena_offset;
}

Result<LayerDescriptor> build_single_visit_descriptor(
    const Ink5Loader& loader,
    const std::array<GPUAddress, 4>& bases,
    uint32_t visit_idx,
    uint32_t phys,
    uint8_t stage,
    uint8_t pass_idx,
    uint8_t kv_cache_idx,
    int8_t dspark_tap_slot)
{
    const auto& cfg = loader.config();
    const bool is_global = ((cfg.global_layer_mask >> phys) & 1u) != 0;
    const bool is_core = (stage == INK5_STAGE_CORE);
    const bool has_ctrl = is_core && (pass_idx > 0);
    const bool is_3in = is_global || (pass_idx > 0);
    const bool is_nvfp4 = (phys < cfg.nvfp4_layer_end);
    const bool is_turbo = (loader.profile() == PrecisionProfile::TurboSafe);

    LayerDescriptor d{};
    const std::string pfx = fmt::format("model.llm.layers.{}", phys);

    // Norms
    if (is_global) {
        auto qn = resolve_required_va(loader, bases, pfx + ".q_input_norm.weight");
        auto kn = resolve_required_va(loader, bases, pfx + ".k_input_norm.weight");
        auto vn = resolve_required_va(loader, bases, pfx + ".v_input_norm.weight");
        if (!qn) return std::unexpected(qn.error());
        if (!kn) return std::unexpected(kn.error());
        if (!vn) return std::unexpected(vn.error());
        d.va_q_input_norm = *qn;
        d.va_k_input_norm = *kn;
        d.va_v_input_norm = *vn;
    } else {
        auto an = resolve_required_va(loader, bases, pfx + ".attn_norm.weight");
        if (!an) return std::unexpected(an.error());
        d.va_attn_norm = *an;
    }
    auto mn = resolve_required_va(loader, bases, pfx + ".mlp_norm.weight");
    if (!mn) return std::unexpected(mn.error());
    d.va_mlp_norm = *mn;

    // AttnRes & Cross-Pass Queries
    if (phys > 0) {
        auto aq = resolve_required_va(loader, bases, fmt::format("model.llm.attn_res.attn_queries.{}", phys - 1));
        if (!aq) return std::unexpected(aq.error());
        d.va_attn_res_attn_q = *aq;
        d.attn_res_query_idx = static_cast<int8_t>(phys - 1);
    } else {
        d.va_attn_res_attn_q = 0;
        d.attn_res_query_idx = -1;
    }
    auto mq = resolve_required_va(loader, bases, fmt::format("model.llm.attn_res.mlp_queries.{}", phys));
    if (!mq) return std::unexpected(mq.error());
    d.va_attn_res_mlp_q = *mq;

    if (has_ctrl) {
        const uint32_t cp_row = 2u * (phys - cfg.core_start);
        const uint64_t row_byte_off = static_cast<uint64_t>(cp_row) * cfg.hidden_size * sizeof(float);
        auto cp_am = resolve_required_va(loader, bases, "model.llm.middle_cycle_cross_pass_queries");
        auto cp_kv = resolve_required_va(loader, bases, "model.llm.middle_cycle_cross_pass_kv_queries");
        if (!cp_am) return std::unexpected(cp_am.error());
        if (!cp_kv) return std::unexpected(cp_kv.error());
        d.va_cross_pass_attn_mlp_q    = *cp_am + row_byte_off;
        d.va_cross_pass_kv_q          = *cp_kv + row_byte_off;
        d.cross_pass_query_row_offset = cp_row;

        // 12 Pass-Gate Controller VAs
        auto c_ad = resolve_required_va(loader, bases, pfx + ".controllers.attn.down_weight");
        auto c_af = resolve_required_va(loader, bases, pfx + ".controllers.attn.forget_weight");
        auto c_ag = resolve_required_va(loader, bases, pfx + ".controllers.attn.gain_weight");
        auto c_kd = resolve_required_va(loader, bases, pfx + ".controllers.k.down_weight");
        auto c_kf = resolve_required_va(loader, bases, pfx + ".controllers.k.forget_weight");
        auto c_kg = resolve_required_va(loader, bases, pfx + ".controllers.k.gain_weight");
        auto c_vd = resolve_required_va(loader, bases, pfx + ".controllers.v.down_weight");
        auto c_vf = resolve_required_va(loader, bases, pfx + ".controllers.v.forget_weight");
        auto c_vg = resolve_required_va(loader, bases, pfx + ".controllers.v.gain_weight");
        auto c_md = resolve_required_va(loader, bases, pfx + ".controllers.mlp.down_weight");
        auto c_mf = resolve_required_va(loader, bases, pfx + ".controllers.mlp.forget_weight");
        auto c_mg = resolve_required_va(loader, bases, pfx + ".controllers.mlp.gain_weight");
        if (!c_ad || !c_af || !c_ag || !c_kd || !c_kf || !c_kg ||
            !c_vd || !c_vf || !c_vg || !c_md || !c_mf || !c_mg) {
            return make_error(ErrorCode::NotFound,
                fmt::format("Missing Pass-Gate controller tensors on layer {}", phys));
        }
        d.va_ctrl_attn_down   = *c_ad; d.va_ctrl_attn_forget = *c_af; d.va_ctrl_attn_gain = *c_ag;
        d.va_ctrl_k_down      = *c_kd; d.va_ctrl_k_forget    = *c_kf; d.va_ctrl_k_gain    = *c_kg;
        d.va_ctrl_v_down      = *c_vd; d.va_ctrl_v_forget    = *c_vf; d.va_ctrl_v_gain    = *c_vg;
        d.va_ctrl_mlp_down    = *c_md; d.va_ctrl_mlp_forget  = *c_mf; d.va_ctrl_mlp_gain  = *c_mg;
    } else {
        d.cross_pass_query_row_offset = 0xFFFFFFFFu;
    }

    // Attention Q/G/K/V/O Projections
    auto wq = resolve_required_va(loader, bases, pfx + ".attn.wq_du.weight");
    auto wg = resolve_required_va(loader, bases, pfx + ".attn.gate_attn.weight");
    auto wk = resolve_required_va(loader, bases, pfx + ".attn.wk_dv.weight");
    auto wv = resolve_required_va(loader, bases, pfx + ".attn.wv_dv.weight");
    auto wo = resolve_required_va(loader, bases, pfx + ".attn.wo_ud.weight");
    if (!wq || !wg || !wk || !wv || !wo) {
        return make_error(ErrorCode::NotFound,
            fmt::format("Missing Attention Q/G/K/V/O tensors on layer {}", phys));
    }
    d.va_wq_du     = *wq;
    d.va_gate_attn = *wg;
    d.va_wk_dv     = *wk;
    d.va_wv_dv     = *wv;
    d.va_wo_ud     = *wo;

    // RelPos / L2-Clip / Token-Dependent Sink
    auto wr   = resolve_required_va(loader, bases, pfx + ".attn.wr_du.weight");
    auto qcl  = resolve_required_va(loader, bases, pfx + ".attn.q_l2_clip.scale");
    auto rcl  = resolve_required_va(loader, bases, pfx + ".attn.rel_l2_clip.scale");
    auto rlp  = resolve_required_va(loader, bases, pfx + ".attn.rel_logits_proj.proj");
    auto sink = resolve_required_va(loader, bases, pfx + ".attn.attn_sink_proj.weight");
    if (!wr || !qcl || !rcl || !rlp || !sink) {
        return make_error(ErrorCode::NotFound,
            fmt::format("Missing Attention RelPos/Clip/Sink tensors on layer {}", phys));
    }
    d.va_wr_du            = *wr;
    d.va_q_l2_clip_scale  = *qcl;
    d.va_rel_l2_clip_scale = *rcl;
    d.va_rel_logits_proj  = *rlp;
    d.va_attn_sink_proj   = *sink;

    // All 4 SConv(k=4) Modules
    auto asc = resolve_required_va(loader, bases, pfx + ".attn_sconv.weight");
    auto msc = resolve_required_va(loader, bases, pfx + ".mlp_sconv.weight");
    if (!asc || !msc) {
        return make_error(ErrorCode::NotFound, fmt::format("Missing attn/mlp_sconv on layer {}", phys));
    }
    d.va_attn_sconv = *asc;
    d.va_mlp_sconv  = *msc;
    if (is_global) {
        auto ksw = resolve_required_va(loader, bases, pfx + ".attn.k_sconv.static_w");
        auto ksp = resolve_required_va(loader, bases, pfx + ".attn.k_sconv.weight_proj");
        auto vsw = resolve_required_va(loader, bases, pfx + ".attn.v_sconv.static_w");
        auto vsp = resolve_required_va(loader, bases, pfx + ".attn.v_sconv.weight_proj");
        if (!ksw || !ksp || !vsw || !vsp) {
            return make_error(ErrorCode::NotFound, fmt::format("Missing dynamic KV sconv on global layer {}", phys));
        }
        d.va_k_sconv_w    = *ksw;
        d.va_k_sconv_proj = *ksp;
        d.va_v_sconv_w    = *vsw;
        d.va_v_sconv_proj = *vsp;
    } else {
        auto ksw = resolve_required_va(loader, bases, pfx + ".attn.k_sconv.weight");
        auto vsw = resolve_required_va(loader, bases, pfx + ".attn.v_sconv.weight");
        if (!ksw || !vsw) {
            return make_error(ErrorCode::NotFound, fmt::format("Missing static KV sconv on local layer {}", phys));
        }
        d.va_k_sconv_w    = *ksw;
        d.va_k_sconv_proj = 0;
        d.va_v_sconv_w    = *vsw;
        d.va_v_sconv_proj = 0;
    }

    // MoE Router & Experts
    auto rw  = resolve_required_va(loader, bases, pfx + ".mlp.gate.weight");
    auto rb  = resolve_required_va(loader, bases, pfx + ".mlp.gate.bias");
    const Ink5TensorRecord* rec_w13 = loader.find_record(pfx + ".mlp.experts.w13_weight");
    const Ink5TensorRecord* rec_w2  = loader.find_record(pfx + ".mlp.experts.w2_weight");
    if (!rw || !rb || rec_w13 == nullptr || rec_w2 == nullptr) {
        return make_error(ErrorCode::NotFound, fmt::format("Missing MoE router/experts on layer {}", phys));
    }
    if (bases[rec_w13->arena_id] == 0 || bases[rec_w2->arena_id] == 0) {
        return make_error(ErrorCode::InvalidArgument, "Arena 1 GPU base address is 0");
    }
    d.va_router_weight = *rw;
    d.va_router_bias   = *rb;
    d.va_experts_w13   = bases[rec_w13->arena_id] + rec_w13->arena_offset;
    d.va_experts_w2    = bases[rec_w2->arena_id]  + rec_w2->arena_offset;
    d.expert_w13_stride_bytes = static_cast<uint32_t>(rec_w13->byte_size / cfg.n_routed_experts);
    d.expert_w2_stride_bytes  = static_cast<uint32_t>(rec_w2->byte_size  / cfg.n_routed_experts);

    if (is_nvfp4) {
        auto os13 = resolve_required_va(loader, bases, pfx + ".mlp.experts.w13_outer_scale");
        auto os2  = resolve_required_va(loader, bases, pfx + ".mlp.experts.w2_outer_scale");
        if (!os13 || !os2) {
            return make_error(ErrorCode::NotFound, fmt::format("Missing NVFP4 outer scales on layer {}", phys));
        }
        d.va_experts_w13_outer_scale = *os13;
        d.va_experts_w2_outer_scale  = *os2;

        // Optional Arena 3 INT8 Prefill Mirror
        const Ink5TensorRecord* a3_w13 = loader.find_record(pfx + ".mlp.experts.w13_int8_mirror");
        const Ink5TensorRecord* a3_w2  = loader.find_record(pfx + ".mlp.experts.w2_int8_mirror");
        if (a3_w13 != nullptr && a3_w2 != nullptr && bases[INK5_ARENA_3_INT8_MIRROR] != 0) {
            d.va_arena3_w13_int8      = bases[INK5_ARENA_3_INT8_MIRROR] + a3_w13->arena_offset;
            d.va_arena3_w2_int8       = bases[INK5_ARENA_3_INT8_MIRROR] + a3_w2->arena_offset;
            d.arena3_w13_stride_bytes = static_cast<uint32_t>(a3_w13->byte_size / cfg.n_routed_experts);
            d.arena3_w2_stride_bytes  = static_cast<uint32_t>(a3_w2->byte_size  / cfg.n_routed_experts);
        }
    }

    // Topology, Cache & State Indices
    d.visit_idx             = static_cast<uint8_t>(visit_idx);
    d.physical_layer_id     = static_cast<uint8_t>(phys);
    d.stage                 = stage;
    d.pass_idx              = pass_idx;
    d.is_global             = is_global ? 1u : 0u;
    d.is_3_input            = is_3in ? 1u : 0u;
    d.has_controllers       = has_ctrl ? 1u : 0u;
    d.is_dynamic_kv_sconv   = is_global ? 1u : 0u;
    d.attn_proj_format      = is_turbo ? INK5_ATTN_FMT_INT8_G64 : INK5_ATTN_FMT_BF16;
    d.expert_quant_format   = is_nvfp4 ? INK5_EXPERT_FMT_NVFP4_32x64
                                       : (is_turbo ? INK5_EXPERT_FMT_INT8_G64_64x64 : INK5_EXPERT_FMT_MXFP8_64x64);
    d.kv_cache_idx          = kv_cache_idx;
    d.sconv_state_idx       = static_cast<uint8_t>(visit_idx);
    const uint32_t blk_sz   = std::max(1u, cfg.n_layers_per_attn_res_blk);
    d.attn_res_block_idx    = static_cast<uint8_t>(visit_idx / blk_sz);
    d.is_attn_res_block_end = ((visit_idx % blk_sz) == (blk_sz - 1u)) ? 1u : 0u;
    d.dspark_tap_slot       = dspark_tap_slot;

    uint32_t vflags = 0;
    if (is_global)               vflags |= INK5_VFLAG_GLOBAL | INK5_VFLAG_DYNAMIC_KV_SCONV;
    if (is_3in)                  vflags |= INK5_VFLAG_3_INPUT;
    if (has_ctrl)                vflags |= INK5_VFLAG_HAS_CONTROLLERS;
    if (d.va_arena3_w13_int8)    vflags |= INK5_VFLAG_HAS_ARENA3;
    if (phys == 0)               vflags |= INK5_VFLAG_SKIP_ATTNRES_ATTN;
    if (d.is_attn_res_block_end) vflags |= INK5_VFLAG_ATTNRES_BLOCK_END;
    d.visit_flags = vflags;

    return d;
}

} // namespace

Result<Ink5ResolvedDescriptors> Ink5Loader::resolve_gpu_descriptors(
    const std::array<GPUAddress, 4>& arena_gpu_bases,
    GPUAddress layer_desc_table_va,
    uint32_t mtp_tap_index_mode_override) const
{
    if (!is_open()) {
        return make_error(ErrorCode::InvalidArgument, "Ink5Loader is not open");
    }
    const auto& cfg = header_.config;
    const uint32_t total_visits = cfg.core_start + (cfg.core_end - cfg.core_start) * cfg.num_passes
                                + (cfg.num_physical_layers - cfg.core_end);
    if (total_visits != INK5_N_LOGICAL_VISITS) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("resolve_gpu_descriptors requires 48 logical visits (got {}); use resolve_varloop_descriptors",
                        total_visits));
    }

    const uint32_t tap_mode = (mtp_tap_index_mode_override == 0xFFFFFFFFu)
        ? cfg.mtp_tap_index_mode
        : mtp_tap_index_mode_override;

    Ink5ResolvedDescriptors out{};
    uint8_t swa_idx  = 0;
    uint8_t glob_idx = 0;
    uint32_t visit   = 0;

    auto tap_slot_for_visit = [&](uint32_t v) -> int8_t {
        if ((header_.profile_flags & INK5_FLAG_HAS_DSPARK_MTP) == 0 || cfg.num_passes != 3) {
            return -1;
        }
        if (tap_mode == 0u) {
            // Mode 0: 0-based {V5, V23, V41} -> slots {0, 1, 2}; slot 3 = post-norm after V47
            for (int i = 0; i < 3; ++i) {
                if (v == cfg.mtp_target_layer_ids[i]) return static_cast<int8_t>(i);
            }
            return -1;
        }
        if (tap_mode == 1u) {
            // Mode 1: pre-hidden entering {5, 23, 41} == post-hidden exiting {V4, V22, V40}; slot 3 = post-norm
            for (int i = 0; i < 3; ++i) {
                if (cfg.mtp_target_layer_ids[i] > 0 && v == cfg.mtp_target_layer_ids[i] - 1u) {
                    return static_cast<int8_t>(i);
                }
            }
            return -1;
        }
        // Mode 2: 1-based outputs of {V4, V22, V40, V47}
        for (int i = 0; i < 4; ++i) {
            if (cfg.mtp_target_layer_ids[i] > 0 && v == cfg.mtp_target_layer_ids[i] - 1u) {
                return static_cast<int8_t>(i);
            }
        }
        return -1;
    };

    auto push_visit = [&](uint32_t phys, uint8_t stage, uint8_t pass_idx) -> Status {
        const bool is_glob = ((cfg.global_layer_mask >> phys) & 1u) != 0;
        const uint8_t kvi = is_glob ? glob_idx++ : swa_idx++;
        auto desc = build_single_visit_descriptor(
            *this, arena_gpu_bases, visit, phys, stage, pass_idx, kvi, tap_slot_for_visit(visit));
        if (!desc) return std::unexpected(desc.error());
        out.layers[visit++] = *desc;
        return {};
    };

    // Prelude: L0..core_start-1
    for (uint32_t l = 0; l < cfg.core_start; ++l) {
        if (auto st = push_visit(l, INK5_STAGE_PRELUDE, 0); !st) return std::unexpected(st.error());
    }
    // Looped Core: [core_start..core_end) x num_passes
    for (uint32_t p = 0; p < cfg.num_passes; ++p) {
        for (uint32_t l = cfg.core_start; l < cfg.core_end; ++l) {
            if (auto st = push_visit(l, INK5_STAGE_CORE, static_cast<uint8_t>(p)); !st) {
                return std::unexpected(st.error());
            }
        }
    }
    // Coda: core_end..num_physical_layers-1
    for (uint32_t l = cfg.core_end; l < cfg.num_physical_layers; ++l) {
        if (auto st = push_visit(l, INK5_STAGE_CODA, 0); !st) return std::unexpected(st.error());
    }

    // Global Descriptor
    auto& g = out.global;
    auto v_emb  = resolve_required_va(*this, arena_gpu_bases, "model.llm.embed.weight");
    auto v_en   = resolve_required_va(*this, arena_gpu_bases, "model.llm.embed_norm.weight");
    auto v_outq = resolve_required_va(*this, arena_gpu_bases, "model.llm.attn_res.output_query");
    auto v_fn   = resolve_required_va(*this, arena_gpu_bases, "model.llm.norm.weight");
    auto v_lm   = resolve_required_va(*this, arena_gpu_bases, "model.llm.unembed.weight");
    if (!v_emb || !v_en || !v_outq || !v_fn || !v_lm) {
        return make_error(ErrorCode::NotFound, "Missing global embed/norm/output_query/unembed records");
    }
    g.va_embed                 = *v_emb;
    g.va_embed_norm            = *v_en;
    g.va_attn_res_output_query = *v_outq;
    g.va_final_norm            = *v_fn;
    g.va_lm_head               = *v_lm;
    g.va_layer_descriptors     = layer_desc_table_va;
    g.lm_head_format           = (profile() == PrecisionProfile::TurboSafe)
                                     ? INK5_FMT_INT8_G64_PKT_64x64
                                     : INK5_FMT_BF16;
    g.lm_head_padded_rows      = cfg.padded_lm_head_vocab;
    g.valid_vocab_limit        = cfg.unpadded_vocab_size;
    g.dspark_post_norm_tap_slot = ((header_.profile_flags & INK5_FLAG_HAS_DSPARK_MTP) && tap_mode <= 1u) ? 3 : -1;

    // DSpark / MTP Descriptors (mtp.safetensors) — strict VA validation when flagged present
    if (header_.profile_flags & INK5_FLAG_HAS_DSPARK_MTP) {
        auto req_mtp = [&](std::string_view key, GPUAddress& dst) -> Status {
            auto r = resolve_required_va(*this, arena_gpu_bases, key);
            if (!r) return std::unexpected(r.error());
            dst = *r;
            return {};
        };
        if (auto st = req_mtp("mtp.fuse_weight", g.va_mtp_fuse_weight); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.mask_embed", g.va_mtp_mask_embed); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.norm.weight", g.va_mtp_norm); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.markov_head.dflare_norm.weight", g.va_mtp_markov_dflare_norm); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.markov_head.markov_w1.weight", g.va_mtp_markov_w1); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.markov_head.rnn_proj.weight", g.va_mtp_markov_rnn_proj_w); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.markov_head.rnn_proj.bias", g.va_mtp_markov_rnn_proj_b); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.markov_head.hidden_out.weight", g.va_mtp_markov_hidden_out_w); !st) return std::unexpected(st.error());
        if (auto st = req_mtp("mtp.markov_head.hidden_out.bias", g.va_mtp_markov_hidden_out_b); !st) return std::unexpected(st.error());

        if (header_.profile_flags & INK5_FLAG_DSPARK_TOP32K_HEAD) {
            if (auto st = req_mtp("mtp.derived.top32k_head.weight", g.va_mtp_top32k_head); !st) return std::unexpected(st.error());
            if (auto st = req_mtp("mtp.derived.top32k_remap_lut", g.va_mtp_top32k_remap_lut); !st) return std::unexpected(st.error());
            if (auto st = req_mtp("mtp.derived.top32k_bitmap", g.va_mtp_top32k_bitmap); !st) return std::unexpected(st.error());
        }

        const uint32_t mtp_w_fmt = (header_.profile_flags & INK5_FLAG_DSPARK_W4_BODY)
                                       ? INK5_FMT_W4_G64_PKT_64x64
                                       : INK5_FMT_BF16;
        const uint32_t n_mtp = std::min(cfg.mtp_num_layers, uint32_t(INK5_MTP_N_LAYERS));
        for (uint32_t i = 0; i < n_mtp; ++i) {
            auto& ml = g.mtp_layers[i];
            const std::string mp = fmt::format("mtp.layers.{}", i);
            if (auto st = req_mtp(mp + ".dflare_norm.weight", ml.va_dflare_norm); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".input_layernorm.weight", ml.va_input_layernorm); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".post_attention_layernorm.weight", ml.va_post_attn_layernorm); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.q_norm.weight", ml.va_q_norm); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.k_norm.weight", ml.va_k_norm); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.k_norm_ctx.weight", ml.va_k_norm_ctx); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.q_proj.weight", ml.va_q_proj); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.k_proj.weight", ml.va_k_proj); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.v_proj.weight", ml.va_v_proj); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.k_proj_ctx.weight", ml.va_k_proj_ctx); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.v_proj_ctx.weight", ml.va_v_proj_ctx); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".self_attn.o_proj.weight", ml.va_o_proj); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".mlp.gate_proj.weight", ml.va_gate_proj); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".mlp.up_proj.weight", ml.va_up_proj); !st) return std::unexpected(st.error());
            if (auto st = req_mtp(mp + ".mlp.down_proj.weight", ml.va_down_proj); !st) return std::unexpected(st.error());
            ml.layer_idx              = i;
            ml.is_local_swa           = ((cfg.mtp_local_layer_mask >> i) & 1u);
            ml.weight_format          = mtp_w_fmt;
        }
    }

    return out;
}

Result<std::vector<LayerDescriptor>> Ink5Loader::resolve_varloop_descriptors(
    uint32_t num_passes,
    const std::array<GPUAddress, 4>& arena_gpu_bases) const
{
    if (!is_open()) {
        return make_error(ErrorCode::InvalidArgument, "Ink5Loader is not open");
    }
    if (num_passes < 1u || num_passes > 10u) {
        return make_error(ErrorCode::InvalidArgument,
            fmt::format("varloop num_passes must be in [1..10], got {}", num_passes));
    }
    const auto& cfg = header_.config;
    const uint32_t total = cfg.core_start + (cfg.core_end - cfg.core_start) * num_passes
                         + (cfg.num_physical_layers - cfg.core_end);
    std::vector<LayerDescriptor> out;
    out.reserve(total);

    uint8_t swa_idx  = 0;
    uint8_t glob_idx = 0;
    uint32_t visit   = 0;

    auto push_visit = [&](uint32_t phys, uint8_t stage, uint8_t pass_idx) -> Status {
        const bool is_glob = ((cfg.global_layer_mask >> phys) & 1u) != 0;
        const uint8_t kvi = is_glob ? glob_idx++ : swa_idx++;
        // DSpark taps strictly disabled (-1) whenever num_passes != 3
        int8_t tap = -1;
        if (num_passes == 3u && (header_.profile_flags & INK5_FLAG_HAS_DSPARK_MTP)) {
            if (cfg.mtp_tap_index_mode == 0u) {
                for (int i = 0; i < 3; ++i) {
                    if (visit == cfg.mtp_target_layer_ids[i]) tap = static_cast<int8_t>(i);
                }
            } else {
                const int lim = (cfg.mtp_tap_index_mode == 1u) ? 3 : 4;
                for (int i = 0; i < lim; ++i) {
                    if (cfg.mtp_target_layer_ids[i] > 0 && visit == cfg.mtp_target_layer_ids[i] - 1u) {
                        tap = static_cast<int8_t>(i);
                    }
                }
            }
        }
        auto desc = build_single_visit_descriptor(
            *this, arena_gpu_bases, visit, phys, stage, pass_idx, kvi, tap);
        if (!desc) return std::unexpected(desc.error());
        out.push_back(*desc);
        ++visit;
        return {};
    };

    for (uint32_t l = 0; l < cfg.core_start; ++l) {
        if (auto st = push_visit(l, INK5_STAGE_PRELUDE, 0); !st) return std::unexpected(st.error());
    }
    for (uint32_t p = 0; p < num_passes; ++p) {
        for (uint32_t l = cfg.core_start; l < cfg.core_end; ++l) {
            if (auto st = push_visit(l, INK5_STAGE_CORE, static_cast<uint8_t>(p)); !st) {
                return std::unexpected(st.error());
            }
        }
    }
    for (uint32_t l = cfg.core_end; l < cfg.num_physical_layers; ++l) {
        if (auto st = push_visit(l, INK5_STAGE_CODA, 0); !st) return std::unexpected(st.error());
    }
    return out;
}

} // namespace octoling
