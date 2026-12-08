#include "octoling/lora_adapter.hpp"
#include "octoling/target_graph.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";      \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                                        \
    do {                                                                                       \
        const auto _va = (a);                                                                  \
        const auto _vb = (b);                                                                  \
        if (!(_va == _vb)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #a " (" << _va       \
                      << ") != " #b " (" << _vb << ")\n";                                      \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t dtype = 0; // 0=F32, 1=F16, 30=BF16
    std::vector<uint8_t> raw_bytes;
};

template <typename T>
void write_pod(std::vector<uint8_t>& buf, T v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

void write_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_pod<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

void write_synthetic_gguf(
    const std::filesystem::path& path,
    uint32_t version,
    uint32_t alignment,
    bool has_alpha,
    float alpha,
    const std::vector<SynthTensor>& tensors)
{
    std::vector<uint8_t> hdr;
    write_pod<uint32_t>(hdr, 0x46554747u); // "GGUF"
    write_pod<uint32_t>(hdr, version);
    write_pod<uint64_t>(hdr, static_cast<uint64_t>(tensors.size()));
    const uint64_t n_kv = 2ull + (has_alpha ? 1ull : 0ull) + (alignment != 32u ? 1ull : 0ull);
    write_pod<uint64_t>(hdr, n_kv);

    write_gguf_str(hdr, "general.name");
    write_pod<uint32_t>(hdr, 8u);
    write_gguf_str(hdr, "synthetic_test_lora");

    write_gguf_str(hdr, "general.architecture");
    write_pod<uint32_t>(hdr, 8u);
    write_gguf_str(hdr, "inkling2_loop");

    if (has_alpha) {
        write_gguf_str(hdr, "adapter.lora_alpha");
        write_pod<uint32_t>(hdr, 6u);
        write_pod<float>(hdr, alpha);
    }
    if (alignment != 32u) {
        write_gguf_str(hdr, "general.alignment");
        write_pod<uint32_t>(hdr, 4u);
        write_pod<uint32_t>(hdr, alignment);
    }

    auto align_up = [](uint64_t v, uint64_t a) -> uint64_t {
        return (a <= 1ull) ? v : ((v + a - 1ull) & ~(a - 1ull));
    };

    uint64_t rel_off = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
        rel_off = align_up(rel_off, alignment);
        offsets.push_back(rel_off);
        rel_off += static_cast<uint64_t>(t.raw_bytes.size());
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        write_gguf_str(hdr, t.name);
        write_pod<uint32_t>(hdr, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) write_pod<uint64_t>(hdr, d);
        write_pod<uint32_t>(hdr, t.dtype);
        write_pod<uint64_t>(hdr, offsets[i]);
    }

    const size_t data_off = static_cast<size_t>(align_up(hdr.size(), alignment));
    hdr.resize(data_off, 0u);

    std::ofstream ofs(path, std::ios::out | std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    uint64_t cur = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (offsets[i] > cur) {
            std::vector<uint8_t> pad(static_cast<size_t>(offsets[i] - cur), 0u);
            ofs.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
            cur = offsets[i];
        }
        ofs.write(reinterpret_cast<const char*>(tensors[i].raw_bytes.data()),
                  static_cast<std::streamsize>(tensors[i].raw_bytes.size()));
        cur += static_cast<uint64_t>(tensors[i].raw_bytes.size());
    }
}

std::vector<uint8_t> make_f32_bytes(size_t count, float val) {
    std::vector<uint8_t> out(count * sizeof(float));
    auto* p = reinterpret_cast<float*>(out.data());
    for (size_t i = 0; i < count; ++i) p[i] = val;
    return out;
}

std::vector<uint8_t> make_u16_bytes(size_t count, uint16_t bits) {
    std::vector<uint8_t> out(count * sizeof(uint16_t));
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < count; ++i) p[i] = bits;
    return out;
}

void test_abi_and_scale_math() {
    EXPECT_EQ(sizeof(Ink5LoraLayerDesc), 48ull);
    EXPECT_EQ(sizeof(Ink5LoraDescriptor), 1184ull);

    EXPECT_TRUE(std::fabs(octoling::LoraAdapter::compute_effective_scale(1.0f, true, 1.0f, 1u) - 1.0f) < 1e-7f);
    EXPECT_TRUE(std::fabs(octoling::LoraAdapter::compute_effective_scale(0.5f, true, 16.0f, 8u) - 1.0f) < 1e-7f);
    EXPECT_TRUE(std::fabs(octoling::LoraAdapter::compute_effective_scale(0.75f, false, 99.0f, 4u) - 0.75f) < 1e-7f);
    EXPECT_TRUE(std::fabs(octoling::LoraAdapter::compute_effective_scale(0.0f, true, 16.0f, 4u)) == 0.0f);
    EXPECT_TRUE(std::fabs(octoling::LoraAdapter::compute_effective_scale(1.0f, true, 16.0f, 0u)) == 0.0f);

    EXPECT_EQ(std::string(octoling::kernel_spec(octoling::KernelId::LoraEmbedLookupNorm).function_name),
              std::string("inkling_lora_embed_lookup_norm"));
    EXPECT_EQ(std::string(octoling::kernel_spec(octoling::KernelId::LoraWoAdd).function_name),
              std::string("inkling_lora_wo_add"));
    EXPECT_EQ(std::string(octoling::kernel_spec(octoling::KernelId::LoraMoeDownDecodeAdd).function_name),
              std::string("inkling_lora_moe_down_decode_add"));
    EXPECT_EQ(std::string(octoling::kernel_spec(octoling::KernelId::LoraMoeDownBatchedProj).function_name),
              std::string("inkling_lora_moe_down_batched_proj"));
    EXPECT_EQ(std::string(octoling::kernel_spec(octoling::KernelId::LoraMoeDownBatchedAdd).function_name),
              std::string("inkling_lora_moe_down_batched_add"));
    EXPECT_TRUE(octoling::kernel_spec(octoling::KernelId::LoraWoAdd).is_safe_library);
}

void test_synthetic_gguf_parsing() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "octoling_test_lora";
    std::filesystem::create_directories(tmp_dir);

    // 1. Standard shapes + mixed F32 / F16 (0x3C00 = 1.0) / BF16 (0x3F80 = 1.0) + alignment 64
    const auto p_std = tmp_dir / "synth_std.gguf";
    {
        std::vector<SynthTensor> ts;
        ts.push_back({"token_embd.weight.lora_a", {2ull, INK5_VOCAB_SIZE}, 30u, make_u16_bytes(2ull * INK5_VOCAB_SIZE, 0x3F80u)});
        ts.push_back({"token_embd.weight.lora_b", {2ull, INK5_D_MODEL}, 1u, make_u16_bytes(2ull * INK5_D_MODEL, 0x3C00u)});
        ts.push_back({"blk.0.attn_output.weight.lora_a", {INK5_Q_DIM, 4ull}, 0u, make_f32_bytes(4ull * INK5_Q_DIM, 0.25f)});
        ts.push_back({"blk.0.attn_output.weight.lora_b", {4ull, INK5_D_MODEL}, 1u, make_u16_bytes(4ull * INK5_D_MODEL, 0x3800u)});
        ts.push_back({"blk.23.ffn_down_exps.weight.lora_a", {INK5_D_FF, 2ull, INK5_N_EXPERTS}, 30u,
                      make_u16_bytes(uint64_t(INK5_N_EXPERTS) * 2ull * INK5_D_FF, 0x3F00u)});
        ts.push_back({"blk.23.ffn_down_exps.weight.lora_b", {2ull, INK5_D_MODEL, INK5_N_EXPERTS}, 0u,
                      make_f32_bytes(uint64_t(INK5_N_EXPERTS) * 2ull * INK5_D_MODEL, -0.125f)});
        write_synthetic_gguf(p_std, 3u, 64u, true, 8.0f, ts);
    }

    auto res = octoling::LoraAdapter::inspect(p_std, true);
    EXPECT_TRUE(res.has_value());
    if (res) {
        EXPECT_EQ(res->gguf_version, 3u);
        EXPECT_EQ(res->loaded_tensors, 6ull);
        EXPECT_EQ(res->total_sites, 3u);
        EXPECT_TRUE(res->has_embed);
        EXPECT_EQ(res->embed_rank, 2u);
        EXPECT_EQ(res->wo_layers, 1u);
        EXPECT_EQ(res->wo_ranks[0], 4u);
        EXPECT_EQ(res->moe_down_layers, 1u);
        EXPECT_EQ(res->moe_down_ranks[23], 2u);
        EXPECT_EQ(res->max_rank, 4u);
        EXPECT_EQ(res->max_moe_rank, 2u);
        EXPECT_TRUE(res->has_lora_alpha);
        EXPECT_TRUE(std::fabs(res->lora_alpha - 8.0f) < 1e-6f);
        EXPECT_EQ(res->nan_inf_count, 0ull);
    }

    // 2. Transposed token_embd dims (201024, rank) and (2304, rank) + missing alpha
    const auto p_tr = tmp_dir / "synth_transposed.gguf";
    {
        std::vector<SynthTensor> ts;
        ts.push_back({"token_embd.weight.lora_a", {INK5_VOCAB_SIZE, 3ull}, 0u, make_f32_bytes(3ull * INK5_VOCAB_SIZE, 0.1f)});
        ts.push_back({"token_embd.weight.lora_b", {INK5_D_MODEL, 3ull}, 0u, make_f32_bytes(3ull * INK5_D_MODEL, 0.2f)});
        write_synthetic_gguf(p_tr, 2u, 32u, false, 0.0f, ts);
    }

    auto res_tr = octoling::LoraAdapter::inspect(p_tr, true);
    EXPECT_TRUE(res_tr.has_value());
    if (res_tr) {
        EXPECT_EQ(res_tr->gguf_version, 2u);
        EXPECT_TRUE(res_tr->has_embed);
        EXPECT_EQ(res_tr->embed_rank, 3u);
        EXPECT_TRUE(!res_tr->has_lora_alpha);
        EXPECT_EQ(res_tr->nan_inf_count, 0ull);
    }

    // 3. Mismatched A/B rank error check
    const auto p_bad = tmp_dir / "synth_mismatch.gguf";
    {
        std::vector<SynthTensor> ts;
        ts.push_back({"blk.0.attn_output.weight.lora_a", {INK5_Q_DIM, 2ull}, 0u, make_f32_bytes(2ull * INK5_Q_DIM, 0.0f)});
        ts.push_back({"blk.0.attn_output.weight.lora_b", {4ull, INK5_D_MODEL}, 0u, make_f32_bytes(4ull * INK5_D_MODEL, 0.0f)});
        write_synthetic_gguf(p_bad, 3u, 32u, true, 1.0f, ts);
    }
    auto res_bad = octoling::LoraAdapter::inspect(p_bad, true);
    EXPECT_TRUE(!res_bad.has_value());

    // 4. NaN detection check
    const auto p_nan = tmp_dir / "synth_nan.gguf";
    {
        auto b = make_f32_bytes(INK5_Q_DIM, 0.0f);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(b.data(), &qnan, sizeof(qnan));
        std::vector<SynthTensor> ts;
        ts.push_back({"blk.0.attn_output.weight.lora_a", {INK5_Q_DIM, 1ull}, 0u, b});
        ts.push_back({"blk.0.attn_output.weight.lora_b", {1ull, INK5_D_MODEL}, 0u, make_f32_bytes(INK5_D_MODEL, 0.0f)});
        write_synthetic_gguf(p_nan, 3u, 32u, true, 1.0f, ts);
    }
    auto res_nan = octoling::LoraAdapter::inspect(p_nan, true);
    EXPECT_TRUE(res_nan.has_value());
    if (res_nan) {
        EXPECT_EQ(res_nan->nan_inf_count, 1ull);
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

void test_real_uncensored_gguf() {
#if defined(OCTOLING_SOURCE_DIR)
    const std::filesystem::path real_path =
        std::filesystem::path(OCTOLING_SOURCE_DIR) / "model" / "Inkling-2-Mini-Uncensored-LoRA.gguf";
    std::error_code ec;
    if (!std::filesystem::exists(real_path, ec)) {
        std::cout << "[test_lora] Skipping real GGUF check (not found at " << real_path << ")\n";
        return;
    }

    auto res = octoling::LoraAdapter::inspect(real_path, true);
    EXPECT_TRUE(res.has_value());
    if (res) {
        EXPECT_EQ(res->gguf_version, 3u);
        EXPECT_EQ(res->total_tensors, 98ull);
        EXPECT_EQ(res->loaded_tensors, 98ull);
        EXPECT_EQ(res->ignored_tensors, 0ull);
        EXPECT_EQ(res->total_sites, 49u);
        EXPECT_TRUE(res->has_embed);
        EXPECT_EQ(res->embed_rank, 1u);
        EXPECT_EQ(res->wo_layers, 24u);
        EXPECT_EQ(res->moe_down_layers, 24u);
        EXPECT_EQ(res->max_rank, 1u);
        EXPECT_EQ(res->max_moe_rank, 1u);
        EXPECT_TRUE(res->has_lora_alpha);
        EXPECT_TRUE(std::fabs(res->lora_alpha - 1.0f) < 1e-6f);
        EXPECT_EQ(res->nan_inf_count, 0ull);
        std::cout << "[test_lora] Verified " << real_path.filename().string()
                  << ": sites=" << res->total_sites
                  << " rank=" << res->max_rank
                  << " alpha=" << res->lora_alpha
                  << " fp32_mib=" << (double(res->fp32_weights_bytes) / (1024.0 * 1024.0))
                  << " nan_inf=" << res->nan_inf_count << "\n";
    }
#endif
}

} // namespace

int main() {
    test_abi_and_scale_math();
    test_synthetic_gguf_parsing();
    test_real_uncensored_gguf();

    if (g_failures != 0) {
        std::cerr << "[test_lora] FAILED with " << g_failures << " assertion(s)\n";
        return 1;
    }
    std::cout << "[test_lora] ALL CHECKS PASSED\n";
    return 0;
}
