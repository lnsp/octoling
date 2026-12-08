#include "octoling/lora_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace octoling {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian
constexpr uint32_t kGgmlTypeF32 = 0u;
constexpr uint32_t kGgmlTypeF16 = 1u;
constexpr uint32_t kGgmlTypeBF16 = 30u;

constexpr size_t kSliceAlign = 128ull;

constexpr size_t align_up_sz(size_t v, size_t align) noexcept {
    return (align <= 1ull) ? v : ((v + align - 1ull) & ~(align - 1ull));
}

// IEEE-754 half (FP16) -> FP32 conversion (zero external deps, exact for normals/subnormals/inf/nan)
float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    uint32_t exp = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

class BinaryReader {
public:
    explicit BinaryReader(std::ifstream& ifs, uint64_t file_size) noexcept
        : ifs_(ifs), file_size_(file_size) {}

    template <typename T>
    [[nodiscard]] Result<T> read_pod() {
        T v{};
        if (pos_ + sizeof(T) > file_size_) {
            return make_error(ErrorCode::InvalidArgument, "Unexpected EOF while reading GGUF header");
        }
        ifs_.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
        if (!ifs_) {
            return make_error(ErrorCode::IoError, "I/O error while reading GGUF");
        }
        pos_ += sizeof(T);
        return v;
    }

    [[nodiscard]] Result<std::string> read_string() {
        auto len_r = read_pod<uint64_t>();
        if (!len_r) return std::unexpected(len_r.error());
        const uint64_t len = *len_r;
        if (len > (1ull << 24) || pos_ + len > file_size_) {
            return make_error(ErrorCode::InvalidArgument, "Invalid GGUF string length");
        }
        std::string s(static_cast<size_t>(len), '\0');
        if (len > 0) {
            ifs_.read(s.data(), static_cast<std::streamsize>(len));
            if (!ifs_) {
                return make_error(ErrorCode::IoError, "I/O error while reading GGUF string");
            }
            pos_ += len;
        }
        return s;
    }

    [[nodiscard]] Status skip_value(uint32_t vtype, int depth = 0) {
        if (depth > 8) {
            return make_error(ErrorCode::InvalidArgument, "GGUF nested array depth exceeded");
        }
        switch (vtype) {
            case 0: // UINT8
            case 1: // INT8
            case 7: // BOOL
                return skip_bytes(1);
            case 2: // UINT16
            case 3: // INT16
                return skip_bytes(2);
            case 4: // UINT32
            case 5: // INT32
            case 6: // FLOAT32
                return skip_bytes(4);
            case 8: { // STRING
                auto s = read_string();
                if (!s) return std::unexpected(s.error());
                return {};
            }
            case 9: { // ARRAY
                auto et_r = read_pod<uint32_t>();
                if (!et_r) return std::unexpected(et_r.error());
                auto cnt_r = read_pod<uint64_t>();
                if (!cnt_r) return std::unexpected(cnt_r.error());
                for (uint64_t i = 0; i < *cnt_r; ++i) {
                    auto st = skip_value(*et_r, depth + 1);
                    if (!st) return st;
                }
                return {};
            }
            case 10: // UINT64
            case 11: // INT64
            case 12: // FLOAT64
                return skip_bytes(8);
            default:
                return make_error(ErrorCode::InvalidArgument, "Unsupported GGUF metadata value type: " + std::to_string(vtype));
        }
    }

    [[nodiscard]] Status skip_bytes(uint64_t n) {
        if (pos_ + n > file_size_) {
            return make_error(ErrorCode::InvalidArgument, "Unexpected EOF while skipping GGUF metadata");
        }
        ifs_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        if (!ifs_) {
            return make_error(ErrorCode::IoError, "I/O seek error in GGUF");
        }
        pos_ += n;
        return {};
    }

    [[nodiscard]] uint64_t pos() const noexcept { return pos_; }

private:
    std::ifstream& ifs_;
    uint64_t file_size_ = 0;
    uint64_t pos_ = 0;
};

struct GgufTensorEntry {
    std::string name;
    std::vector<uint64_t> dims; // GGML order: ne0 (innermost), ne1, ne2...
    uint32_t dtype = 0;
    uint64_t rel_offset = 0;
};

enum class TargetSlotKind : uint8_t {
    EmbedA,
    EmbedB,
    WoA,
    WoB,
    MoeDownA,
    MoeDownB,
};

struct ParsedTensorTarget {
    TargetSlotKind kind = TargetSlotKind::EmbedA;
    uint32_t layer = 0;
    uint32_t rank = 0;
    bool transpose_2d = false; // If true, transpose [rows_in, cols_in] -> [cols_in, rows_in]
    uint64_t rows_in = 0;      // Only used when transpose_2d == true
    uint64_t cols_in = 0;      // Only used when transpose_2d == true
    uint64_t num_elems = 0;
    const GgufTensorEntry* entry = nullptr;
};

struct ParsedGgufFile {
    LoraInspectResult info;
    uint64_t data_offset = 0;
    uint64_t file_size = 0;
    std::vector<GgufTensorEntry> raw_tensors;
    std::vector<ParsedTensorTarget> targets;
};

bool parse_layer_prefix(std::string_view name, uint32_t& out_layer, std::string_view& out_rest) noexcept {
    if (!name.starts_with("blk.")) return false;
    size_t i = 4;
    if (i >= name.size() || name[i] < '0' || name[i] > '9') return false;
    uint32_t val = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        val = val * 10u + static_cast<uint32_t>(name[i] - '0');
        ++i;
    }
    if (i >= name.size() || name[i] != '.') return false;
    out_layer = val;
    out_rest = name.substr(i + 1);
    return true;
}

Result<ParsedTensorTarget> classify_tensor(const GgufTensorEntry& t) {
    if (t.dtype != kGgmlTypeF32 && t.dtype != kGgmlTypeF16 && t.dtype != kGgmlTypeBF16) {
        return make_error(ErrorCode::InvalidArgument,
                          "Unsupported GGUF LoRA dtype " + std::to_string(t.dtype) + " for tensor '" + t.name +
                              "' (expected F32=0, F16=1, or BF16=30)");
    }

    auto check_rank = [&](uint64_t r) -> Result<uint32_t> {
        if (r == 0 || r > INK5_LORA_MAX_RANK) {
            return make_error(ErrorCode::InvalidArgument,
                              "LoRA rank " + std::to_string(r) + " out of supported range [1.." +
                                  std::to_string(INK5_LORA_MAX_RANK) + "] for tensor '" + t.name + "'");
        }
        return static_cast<uint32_t>(r);
    };

    ParsedTensorTarget out;
    out.entry = &t;

    if (t.name == "token_embd.weight.lora_a") {
        if (t.dims.size() != 2) {
            return make_error(ErrorCode::InvalidArgument, "token_embd.weight.lora_a must be 2D");
        }
        // Standard GGML: (rank, 201024) -> C [201024, rank]. Also accept transposed (201024, rank) -> C [rank, 201024].
        if (t.dims[1] == INK5_VOCAB_SIZE) {
            auto r = check_rank(t.dims[0]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::EmbedA;
            out.rank = *r;
            out.transpose_2d = false;
            out.num_elems = uint64_t(INK5_VOCAB_SIZE) * uint64_t(*r);
            return out;
        } else if (t.dims[0] == INK5_VOCAB_SIZE) {
            auto r = check_rank(t.dims[1]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::EmbedA;
            out.rank = *r;
            out.transpose_2d = true;
            out.rows_in = *r;
            out.cols_in = INK5_VOCAB_SIZE;
            out.num_elems = uint64_t(INK5_VOCAB_SIZE) * uint64_t(*r);
            return out;
        }
        return make_error(ErrorCode::InvalidArgument,
                          "Unexpected token_embd.weight.lora_a shape [" + std::to_string(t.dims[0]) + ", " +
                              std::to_string(t.dims[1]) + "]");
    }

    if (t.name == "token_embd.weight.lora_b") {
        if (t.dims.size() != 2) {
            return make_error(ErrorCode::InvalidArgument, "token_embd.weight.lora_b must be 2D");
        }
        // Standard GGML: (rank, 2304) -> C [2304, rank]. Also accept transposed (2304, rank) -> C [rank, 2304].
        if (t.dims[1] == INK5_D_MODEL) {
            auto r = check_rank(t.dims[0]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::EmbedB;
            out.rank = *r;
            out.transpose_2d = false;
            out.num_elems = uint64_t(INK5_D_MODEL) * uint64_t(*r);
            return out;
        } else if (t.dims[0] == INK5_D_MODEL) {
            auto r = check_rank(t.dims[1]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::EmbedB;
            out.rank = *r;
            out.transpose_2d = true;
            out.rows_in = *r;
            out.cols_in = INK5_D_MODEL;
            out.num_elems = uint64_t(INK5_D_MODEL) * uint64_t(*r);
            return out;
        }
        return make_error(ErrorCode::InvalidArgument,
                          "Unexpected token_embd.weight.lora_b shape [" + std::to_string(t.dims[0]) + ", " +
                              std::to_string(t.dims[1]) + "]");
    }

    uint32_t layer = 0;
    std::string_view rest;
    if (parse_layer_prefix(t.name, layer, rest)) {
        if (layer >= INK5_N_PHYSICAL_LAYERS) {
            return make_error(ErrorCode::InvalidArgument,
                              "LoRA layer index out of range (" + std::to_string(layer) + ") in '" + t.name + "'");
        }
        out.layer = layer;

        if (rest == "attn_output.weight.lora_a") {
            if (t.dims.size() != 2 || t.dims[0] != INK5_Q_DIM) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Expected attn_output.weight.lora_a GGML shape (3072, rank) for '" + t.name + "'");
            }
            auto r = check_rank(t.dims[1]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::WoA;
            out.rank = *r;
            out.num_elems = uint64_t(*r) * uint64_t(INK5_Q_DIM);
            return out;
        }

        if (rest == "attn_output.weight.lora_b") {
            if (t.dims.size() != 2 || t.dims[1] != INK5_D_MODEL) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Expected attn_output.weight.lora_b GGML shape (rank, 2304) for '" + t.name + "'");
            }
            auto r = check_rank(t.dims[0]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::WoB;
            out.rank = *r;
            out.num_elems = uint64_t(INK5_D_MODEL) * uint64_t(*r);
            return out;
        }

        if (rest == "ffn_down_exps.weight.lora_a") {
            if (t.dims.size() != 3 || t.dims[0] != INK5_D_FF || t.dims[2] != INK5_N_EXPERTS) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Expected ffn_down_exps.weight.lora_a GGML shape (1152, rank, 128) for '" + t.name + "'");
            }
            auto r = check_rank(t.dims[1]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::MoeDownA;
            out.rank = *r;
            out.num_elems = uint64_t(INK5_N_EXPERTS) * uint64_t(*r) * uint64_t(INK5_D_FF);
            return out;
        }

        if (rest == "ffn_down_exps.weight.lora_b") {
            if (t.dims.size() != 3 || t.dims[1] != INK5_D_MODEL || t.dims[2] != INK5_N_EXPERTS) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Expected ffn_down_exps.weight.lora_b GGML shape (rank, 2304, 128) for '" + t.name + "'");
            }
            auto r = check_rank(t.dims[0]);
            if (!r) return std::unexpected(r.error());
            out.kind = TargetSlotKind::MoeDownB;
            out.rank = *r;
            out.num_elems = uint64_t(INK5_N_EXPERTS) * uint64_t(INK5_D_MODEL) * uint64_t(*r);
            return out;
        }
    }

    return make_error(ErrorCode::NotFound, "Unrecognized LoRA tensor: " + t.name);
}

size_t dtype_elem_bytes(uint32_t dtype) noexcept {
    switch (dtype) {
        case kGgmlTypeF32: return 4ull;
        case kGgmlTypeF16:
        case kGgmlTypeBF16: return 2ull;
        default: return 0ull;
    }
}

Result<uint64_t> decode_tensor_to_fp32(
    std::ifstream& ifs,
    uint64_t data_offset,
    uint64_t file_size,
    const ParsedTensorTarget& target,
    float* dst_fp32)
{
    const GgufTensorEntry& t = *target.entry;
    const size_t elem_sz = dtype_elem_bytes(t.dtype);
    const uint64_t byte_len = target.num_elems * uint64_t(elem_sz);
    const uint64_t abs_off = data_offset + t.rel_offset;
    if (abs_off + byte_len > file_size) {
        return make_error(ErrorCode::InvalidArgument,
                          "Tensor '" + t.name + "' extends past EOF (" + std::to_string(abs_off + byte_len) +
                              " > " + std::to_string(file_size) + ")");
    }

    ifs.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed seeking to GGUF tensor '" + t.name + "'");
    }

    std::vector<float> tmp_src;
    float* raw_fp32 = dst_fp32;
    if (target.transpose_2d || dst_fp32 == nullptr) {
        tmp_src.resize(static_cast<size_t>(target.num_elems));
        raw_fp32 = tmp_src.data();
    }

    if (t.dtype == kGgmlTypeF32) {
        ifs.read(reinterpret_cast<char*>(raw_fp32), static_cast<std::streamsize>(byte_len));
        if (!ifs) {
            return make_error(ErrorCode::IoError, "Failed reading F32 tensor '" + t.name + "'");
        }
    } else {
        std::vector<uint16_t> raw16(static_cast<size_t>(target.num_elems));
        ifs.read(reinterpret_cast<char*>(raw16.data()), static_cast<std::streamsize>(byte_len));
        if (!ifs) {
            return make_error(ErrorCode::IoError, "Failed reading 16-bit tensor '" + t.name + "'");
        }
        if (t.dtype == kGgmlTypeF16) {
            for (size_t i = 0; i < raw16.size(); ++i) {
                raw_fp32[i] = fp16_to_fp32(raw16[i]);
            }
        } else {
            for (size_t i = 0; i < raw16.size(); ++i) {
                raw_fp32[i] = bf16_to_fp32(raw16[i]);
            }
        }
    }

    uint64_t bad = 0;
    for (size_t i = 0; i < static_cast<size_t>(target.num_elems); ++i) {
        if (!std::isfinite(raw_fp32[i])) ++bad;
    }

    if (dst_fp32 != nullptr && target.transpose_2d) {
        const size_t R = static_cast<size_t>(target.rows_in);
        const size_t C = static_cast<size_t>(target.cols_in);
        for (size_t r = 0; r < R; ++r) {
            for (size_t c = 0; c < C; ++c) {
                dst_fp32[c * R + r] = raw_fp32[r * C + c];
            }
        }
    }

    return bad;
}

Result<ParsedGgufFile> parse_gguf_header(const std::filesystem::path& gguf_path) {
    std::error_code ec;
    if (!std::filesystem::exists(gguf_path, ec)) {
        return make_error(ErrorCode::NotFound, "GGUF LoRA file not found: " + gguf_path.string());
    }
    const uint64_t fsize = std::filesystem::file_size(gguf_path, ec);
    if (ec || fsize < 24ull) {
        return make_error(ErrorCode::InvalidArgument, "Invalid or truncated GGUF LoRA file: " + gguf_path.string());
    }

    std::ifstream ifs(gguf_path, std::ios::in | std::ios::binary);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to open GGUF LoRA file: " + gguf_path.string());
    }

    BinaryReader r(ifs, fsize);
    auto magic_r = r.read_pod<uint32_t>();
    if (!magic_r) return std::unexpected(magic_r.error());
    if (*magic_r != kGgufMagic) {
        return make_error(ErrorCode::InvalidArgument, "Invalid GGUF magic in " + gguf_path.string());
    }

    auto ver_r = r.read_pod<uint32_t>();
    auto nt_r = r.read_pod<uint64_t>();
    auto nkv_r = r.read_pod<uint64_t>();
    if (!ver_r || !nt_r || !nkv_r) {
        return make_error(ErrorCode::InvalidArgument, "Truncated GGUF header in " + gguf_path.string());
    }
    if (*ver_r != 2u && *ver_r != 3u) {
        return make_error(ErrorCode::InvalidArgument,
                          "Unsupported GGUF version " + std::to_string(*ver_r) + " (expected 2 or 3)");
    }

    ParsedGgufFile parsed;
    parsed.file_size = fsize;
    parsed.info.path = gguf_path;
    parsed.info.gguf_version = *ver_r;
    parsed.info.total_tensors = *nt_r;

    uint64_t gguf_alignment = 32ull;

    for (uint64_t i = 0; i < *nkv_r; ++i) {
        auto key_r = r.read_string();
        if (!key_r) return std::unexpected(key_r.error());
        auto vtype_r = r.read_pod<uint32_t>();
        if (!vtype_r) return std::unexpected(vtype_r.error());

        const std::string& key = *key_r;
        const uint32_t vt = *vtype_r;

        if (key == "adapter.lora_alpha") {
            if (vt == 6u) {
                auto v = r.read_pod<float>();
                if (!v) return std::unexpected(v.error());
                parsed.info.has_lora_alpha = true;
                parsed.info.lora_alpha = *v;
            } else if (vt == 12u) {
                auto v = r.read_pod<double>();
                if (!v) return std::unexpected(v.error());
                parsed.info.has_lora_alpha = true;
                parsed.info.lora_alpha = static_cast<float>(*v);
            } else if (vt == 4u) {
                auto v = r.read_pod<uint32_t>();
                if (!v) return std::unexpected(v.error());
                parsed.info.has_lora_alpha = true;
                parsed.info.lora_alpha = static_cast<float>(*v);
            } else if (vt == 5u) {
                auto v = r.read_pod<int32_t>();
                if (!v) return std::unexpected(v.error());
                parsed.info.has_lora_alpha = true;
                parsed.info.lora_alpha = static_cast<float>(*v);
            } else {
                auto st = r.skip_value(vt);
                if (!st) return std::unexpected(st.error());
            }
        } else if (key == "general.alignment") {
            if (vt == 4u) {
                auto v = r.read_pod<uint32_t>();
                if (!v) return std::unexpected(v.error());
                if (*v > 0u) gguf_alignment = *v;
            } else if (vt == 10u) {
                auto v = r.read_pod<uint64_t>();
                if (!v) return std::unexpected(v.error());
                if (*v > 0ull) gguf_alignment = *v;
            } else {
                auto st = r.skip_value(vt);
                if (!st) return std::unexpected(st.error());
            }
        } else if (key == "general.name" && vt == 8u) {
            auto v = r.read_string();
            if (!v) return std::unexpected(v.error());
            parsed.info.adapter_name = std::move(*v);
        } else if (key == "general.architecture" && vt == 8u) {
            auto v = r.read_string();
            if (!v) return std::unexpected(v.error());
            parsed.info.architecture = std::move(*v);
        } else {
            auto st = r.skip_value(vt);
            if (!st) return std::unexpected(st.error());
        }
    }

    parsed.raw_tensors.reserve(static_cast<size_t>(*nt_r));
    for (uint64_t i = 0; i < *nt_r; ++i) {
        GgufTensorEntry te;
        auto name_r = r.read_string();
        if (!name_r) return std::unexpected(name_r.error());
        te.name = std::move(*name_r);

        auto nd_r = r.read_pod<uint32_t>();
        if (!nd_r) return std::unexpected(nd_r.error());
        if (*nd_r == 0u || *nd_r > 4u) {
            return make_error(ErrorCode::InvalidArgument, "Invalid tensor ndims in GGUF: " + te.name);
        }
        te.dims.resize(*nd_r);
        for (uint32_t d = 0; d < *nd_r; ++d) {
            auto dim_r = r.read_pod<uint64_t>();
            if (!dim_r) return std::unexpected(dim_r.error());
            te.dims[d] = *dim_r;
        }
        auto dt_r = r.read_pod<uint32_t>();
        auto off_r = r.read_pod<uint64_t>();
        if (!dt_r || !off_r) {
            return make_error(ErrorCode::InvalidArgument, "Truncated GGUF tensor entry: " + te.name);
        }
        te.dtype = *dt_r;
        te.rel_offset = *off_r;
        parsed.raw_tensors.push_back(std::move(te));
    }

    parsed.data_offset = align_up_sz(static_cast<size_t>(r.pos()), static_cast<size_t>(gguf_alignment));

    // Classify tensors and verify matching (A, B) pairs & ranks
    uint32_t emb_a_rank = 0, emb_b_rank = 0;
    std::array<uint32_t, INK5_N_PHYSICAL_LAYERS> wo_a_r{}, wo_b_r{};
    std::array<uint32_t, INK5_N_PHYSICAL_LAYERS> moe_a_r{}, moe_b_r{};

    for (const auto& te : parsed.raw_tensors) {
        auto cls = classify_tensor(te);
        if (!cls) {
            if (cls.error().code == ErrorCode::NotFound) {
                ++parsed.info.ignored_tensors;
                continue;
            }
            return std::unexpected(cls.error());
        }
        const ParsedTensorTarget& pt = *cls;
        switch (pt.kind) {
            case TargetSlotKind::EmbedA: emb_a_rank = pt.rank; break;
            case TargetSlotKind::EmbedB: emb_b_rank = pt.rank; break;
            case TargetSlotKind::WoA: wo_a_r[pt.layer] = pt.rank; break;
            case TargetSlotKind::WoB: wo_b_r[pt.layer] = pt.rank; break;
            case TargetSlotKind::MoeDownA: moe_a_r[pt.layer] = pt.rank; break;
            case TargetSlotKind::MoeDownB: moe_b_r[pt.layer] = pt.rank; break;
        }
        parsed.targets.push_back(pt);
    }

    if ((emb_a_rank == 0) != (emb_b_rank == 0) || emb_a_rank != emb_b_rank) {
        return make_error(ErrorCode::InvalidArgument, "Mismatched or incomplete token_embd LoRA A/B pair");
    }
    if (emb_a_rank > 0) {
        parsed.info.has_embed = true;
        parsed.info.embed_rank = emb_a_rank;
        parsed.info.max_rank = std::max(parsed.info.max_rank, emb_a_rank);
        ++parsed.info.total_sites;
    }

    for (uint32_t l = 0; l < INK5_N_PHYSICAL_LAYERS; ++l) {
        if ((wo_a_r[l] == 0) != (wo_b_r[l] == 0) || wo_a_r[l] != wo_b_r[l]) {
            return make_error(ErrorCode::InvalidArgument,
                              "Mismatched or incomplete attn_output LoRA A/B pair at layer " + std::to_string(l));
        }
        if (wo_a_r[l] > 0) {
            parsed.info.wo_ranks[l] = wo_a_r[l];
            parsed.info.max_rank = std::max(parsed.info.max_rank, wo_a_r[l]);
            ++parsed.info.wo_layers;
            ++parsed.info.total_sites;
        }
        if ((moe_a_r[l] == 0) != (moe_b_r[l] == 0) || moe_a_r[l] != moe_b_r[l]) {
            return make_error(ErrorCode::InvalidArgument,
                              "Mismatched or incomplete ffn_down_exps LoRA A/B pair at layer " + std::to_string(l));
        }
        if (moe_a_r[l] > 0) {
            parsed.info.moe_down_ranks[l] = moe_a_r[l];
            parsed.info.max_rank = std::max(parsed.info.max_rank, moe_a_r[l]);
            parsed.info.max_moe_rank = std::max(parsed.info.max_moe_rank, moe_a_r[l]);
            ++parsed.info.moe_down_layers;
            ++parsed.info.total_sites;
        }
    }

    if (parsed.targets.empty()) {
        return make_error(ErrorCode::InvalidArgument,
                          "GGUF LoRA file contains no supported Inkling 2 Mini LoRA tensors: " + gguf_path.string());
    }

    parsed.info.loaded_tensors = parsed.targets.size();
    size_t total_fp32_bytes = 0;
    for (const auto& pt : parsed.targets) {
        total_fp32_bytes = align_up_sz(total_fp32_bytes, kSliceAlign);
        total_fp32_bytes += static_cast<size_t>(pt.num_elems) * sizeof(float);
    }
    parsed.info.fp32_weights_bytes = align_up_sz(total_fp32_bytes, kSliceAlign);

    return parsed;
}

} // namespace

float LoraAdapter::compute_effective_scale(
    float user_scale,
    bool has_alpha,
    float alpha,
    uint32_t rank) noexcept
{
    if (rank == 0u) return 0.0f;
    const float eff_alpha = has_alpha ? alpha : static_cast<float>(rank);
    return user_scale * (eff_alpha / static_cast<float>(rank));
}

Result<LoraInspectResult> LoraAdapter::inspect(
    const std::filesystem::path& gguf_path,
    bool validate_finite)
{
    auto parsed_r = parse_gguf_header(gguf_path);
    if (!parsed_r) return std::unexpected(parsed_r.error());
    auto& parsed = *parsed_r;

    if (validate_finite) {
        std::ifstream ifs(gguf_path, std::ios::in | std::ios::binary);
        if (!ifs) {
            return make_error(ErrorCode::IoError, "Failed to open GGUF LoRA file for validation");
        }
        uint64_t bad_total = 0;
        for (const auto& pt : parsed.targets) {
            auto bad_r = decode_tensor_to_fp32(ifs, parsed.data_offset, parsed.file_size, pt, nullptr);
            if (!bad_r) return std::unexpected(bad_r.error());
            bad_total += *bad_r;
        }
        parsed.info.nan_inf_count = bad_total;
    }

    return parsed.info;
}

Result<LoraAdapter> LoraAdapter::load(
    Metal4Device& device,
    const std::filesystem::path& gguf_path,
    float user_scale,
    uint32_t max_chunk_tokens)
{
    if (!device.valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is invalid");
    }

    auto parsed_r = parse_gguf_header(gguf_path);
    if (!parsed_r) return std::unexpected(parsed_r.error());
    auto& parsed = *parsed_r;

    auto w_buf_r = device.alloc_buffer(
        std::max<size_t>(parsed.info.fp32_weights_bytes, kSliceAlign),
        BufferStorageMode::Shared,
        true,
        "octoling_lora_weights");
    if (!w_buf_r) return std::unexpected(w_buf_r.error());

    auto d_buf_r = device.alloc_buffer(
        sizeof(Ink5LoraDescriptor),
        BufferStorageMode::Shared,
        true,
        "octoling_lora_desc");
    if (!d_buf_r) return std::unexpected(d_buf_r.error());

    const uint32_t eff_max_chunk = std::max<uint32_t>(max_chunk_tokens, 1u);
    const uint32_t eff_moe_rank = std::max<uint32_t>(parsed.info.max_moe_rank, 1u);
    const size_t z_bytes = align_up_sz(
        size_t(eff_max_chunk) * size_t(INK5_TOP_K) * size_t(eff_moe_rank) * sizeof(float),
        kSliceAlign);
    auto z_buf_r = device.alloc_buffer(
        z_bytes,
        BufferStorageMode::Shared,
        true,
        "octoling_lora_z");
    if (!z_buf_r) return std::unexpected(z_buf_r.error());

    std::ifstream ifs(gguf_path, std::ios::in | std::ios::binary);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to open GGUF LoRA file: " + gguf_path.string());
    }

    auto* base_ptr = static_cast<uint8_t*>(w_buf_r->contents());
    const GPUAddress base_va = w_buf_r->gpu_address();

    Ink5LoraDescriptor desc{};
    desc.max_moe_rank = parsed.info.max_moe_rank;

    size_t cursor = 0;
    uint64_t bad_total = 0;
    for (const auto& pt : parsed.targets) {
        cursor = align_up_sz(cursor, kSliceAlign);
        float* dst = reinterpret_cast<float*>(base_ptr + cursor);
        const GPUAddress slice_va = base_va + cursor;

        auto bad_r = decode_tensor_to_fp32(ifs, parsed.data_offset, parsed.file_size, pt, dst);
        if (!bad_r) return std::unexpected(bad_r.error());
        bad_total += *bad_r;

        switch (pt.kind) {
            case TargetSlotKind::EmbedA:
                desc.va_emb_a = slice_va;
                desc.emb_rank = pt.rank;
                break;
            case TargetSlotKind::EmbedB:
                desc.va_emb_b = slice_va;
                desc.emb_rank = pt.rank;
                break;
            case TargetSlotKind::WoA:
                desc.layers[pt.layer].va_wo_a = slice_va;
                desc.layers[pt.layer].wo_rank = pt.rank;
                break;
            case TargetSlotKind::WoB:
                desc.layers[pt.layer].va_wo_b = slice_va;
                desc.layers[pt.layer].wo_rank = pt.rank;
                break;
            case TargetSlotKind::MoeDownA:
                desc.layers[pt.layer].va_moe_down_a = slice_va;
                desc.layers[pt.layer].moe_down_rank = pt.rank;
                break;
            case TargetSlotKind::MoeDownB:
                desc.layers[pt.layer].va_moe_down_b = slice_va;
                desc.layers[pt.layer].moe_down_rank = pt.rank;
                break;
        }
        cursor += static_cast<size_t>(pt.num_elems) * sizeof(float);
    }

    parsed.info.nan_inf_count = bad_total;
    if (bad_total > 0) {
        return make_error(ErrorCode::RuntimeError,
                          "GGUF LoRA contains " + std::to_string(bad_total) + " NaN/Inf values");
    }

    LoraAdapter adapter;
    adapter.info_ = std::move(parsed.info);
    adapter.desc_ = desc;
    adapter.max_chunk_tokens_ = eff_max_chunk;
    adapter.weights_buf_ = std::move(*w_buf_r);
    adapter.desc_buf_ = std::move(*d_buf_r);
    adapter.z_buf_ = std::move(*z_buf_r);
    adapter.set_scale(user_scale);
    return adapter;
}

void LoraAdapter::set_scale(float user_scale) noexcept {
    user_scale_ = user_scale;
    desc_.emb_scale = compute_effective_scale(user_scale, info_.has_lora_alpha, info_.lora_alpha, desc_.emb_rank);
    for (uint32_t l = 0; l < INK5_N_PHYSICAL_LAYERS; ++l) {
        desc_.layers[l].wo_scale = compute_effective_scale(
            user_scale, info_.has_lora_alpha, info_.lora_alpha, desc_.layers[l].wo_rank);
        desc_.layers[l].moe_down_scale = compute_effective_scale(
            user_scale, info_.has_lora_alpha, info_.lora_alpha, desc_.layers[l].moe_down_rank);
    }
    if (desc_buf_.valid()) {
        std::memcpy(desc_buf_.contents(), &desc_, sizeof(desc_));
    }
}

std::string LoraAdapter::summary() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    const double mib = static_cast<double>(info_.fp32_weights_bytes) / (1024.0 * 1024.0);
    oss << "GGUF LoRA '" << info_.path.filename().string() << "'";
    if (!info_.adapter_name.empty()) {
        oss << " (" << info_.adapter_name << ")";
    }
    oss << " | sites=" << info_.total_sites
        << " (embed=" << (info_.has_embed ? 1 : 0)
        << ", wo=" << info_.wo_layers
        << ", moe_down=" << info_.moe_down_layers << ")"
        << " | max_rank=" << info_.max_rank
        << " | alpha=" << (info_.has_lora_alpha ? info_.lora_alpha : static_cast<float>(info_.max_rank))
        << " | scale=" << user_scale_
        << " | weights=" << mib << " MiB";
    if (z_buf_.valid()) {
        oss << " | z_buf=" << (static_cast<double>(z_buf_.logical_length()) / 1024.0) << " KiB";
    }
    return oss.str();
}

} // namespace octoling
