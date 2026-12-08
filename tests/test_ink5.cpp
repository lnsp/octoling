#include "octoling/ink5_format.hpp"
#include "octoling/ink5_loader.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include <fmt/format.h>

#ifndef OCTOLING_SOURCE_DIR
#define OCTOLING_SOURCE_DIR "."  // set by CMake to the repo root
#endif

using namespace octoling;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ++g_failures;                                                      \
            fmt::print(stderr, "[FAIL] {}:{} ({}): ", __FILE__, __LINE__, #cond); \
            fmt::print(stderr, __VA_ARGS__);                                   \
            fmt::print(stderr, "\n");                                          \
        }                                                                      \
    } while (0)

struct SynthTensor {
    std::string           name;
    std::string           dtype;
    std::vector<uint32_t> shape;
    std::vector<uint8_t>  bytes;
};

void write_safetensors_file(const std::string& path, const std::vector<SynthTensor>& tensors) {
    std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t off = 0;
    for (const auto& t : tensors) {
        std::string shp = "[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) shp += ",";
            shp += std::to_string(t.shape[i]);
        }
        shp += "]";
        const uint64_t end = off + t.bytes.size();
        hdr += fmt::format(",\"{}\":{{\"dtype\":\"{}\",\"shape\":{},\"data_offsets\":[{},{}]}}",
                           t.name, t.dtype, shp, off, end);
        off = end;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    const uint64_t hlen = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(t.bytes.data()),
                      static_cast<std::streamsize>(t.bytes.size()));
        }
    }
}

std::vector<uint8_t> make_bf16_vec(size_t n, std::mt19937& rng, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint8_t> out(n * 2);
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16(dist(rng));
    return out;
}

std::vector<uint8_t> make_f32_vec(size_t n, std::mt19937& rng, float lo = -0.5f, float hi = 0.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<uint8_t> out(n * 4);
    auto* p = reinterpret_cast<float*>(out.data());
    for (size_t i = 0; i < n; ++i) p[i] = dist(rng);
    return out;
}

std::vector<uint8_t> make_u8_vec(size_t n, std::mt19937& rng, uint8_t lo, uint8_t hi) {
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(dist(rng));
    return out;
}

// -----------------------------------------------------------------------------
// Test 1: CRC-64/XZ, SHA-256, Scalar Numeric Conversions
// -----------------------------------------------------------------------------
void test_crypto_and_scalars() {
    const uint64_t crc = crc64_xz("123456789", 9);
    CHECK(crc == 0x995DC9BBDF1939FAULL, "CRC-64/XZ check vector mismatch: 0x{:016x}", crc);

    const auto sha = sha256_bytes("abc", 3);
    const std::array<uint8_t, 32> expected_abc = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    };
    CHECK(sha == expected_abc, "SHA-256('abc') mismatch");

    CHECK(std::fabs(bf16_to_f32(f32_to_bf16(-1.75f)) - (-1.75f)) < 1e-6f, "BF16 roundtrip failed");
    CHECK(std::fabs(f16_to_f32(f32_to_f16(0.125f)) - 0.125f) < 1e-6f, "FP16 normal roundtrip failed");
    CHECK(std::fabs(f16_to_f32(f32_to_f16(1e-6f)) - 1e-6f) < 1e-7f, "FP16 subnormal roundtrip failed");
    CHECK(std::fabs(fp8_e4m3fn_to_f32(0x7Eu) - 448.0f) < 1e-4f, "E4M3 max 448 mismatch");
    CHECK(std::fabs(fp8_e4m3fn_to_f32(0x38u) - 1.0f) < 1e-6f, "E4M3 1.0 mismatch");
    CHECK(std::isnan(fp8_e4m3fn_to_f32(0x7Fu)), "E4M3 0x7F must be NaN");
    CHECK(std::fabs(ue8m0_to_f32(127u) - 1.0f) < 1e-6f, "UE8M0(127) must be 1.0");
    CHECK(std::fabs(ue8m0_to_f32(114u) - std::ldexp(1.0f, -13)) < 1e-9f, "UE8M0(114) must be 2^-13");
    CHECK(fp4_e2m1_to_f32(7u) == 6.0f && fp4_e2m1_to_f32(15u) == -6.0f, "FP4 E2M1 +/-6 mismatch");
    fmt::print("[PASS] test_crypto_and_scalars\n");
}

// -----------------------------------------------------------------------------
// Test 2: Exact Bit-for-Bit & Quantization Round-Trip of All 5 Packet Formats
// -----------------------------------------------------------------------------
void test_packet_roundtrips() {
    std::mt19937 rng(42);

    // 2A. NVFP4 32x64 w13 (even=Gate, odd=Up -> interleaved [Gate_pkt, Up_pkt]) & w2
    {
        constexpr uint32_t n_half = 64, k_dim = 128;
        auto w13_raw = make_u8_vec(2 * n_half * (k_dim / 2), rng, 0, 255);
        auto s13_raw = make_u8_vec(2 * n_half * (k_dim / 16), rng, 96, 120);
        // Tag row 0 (Gate 0) vs row 1 (Up 0) distinctly to verify even/odd split
        w13_raw[0] = 0xA5u;
        w13_raw[k_dim / 2] = 0x5Au;

        std::vector<uint8_t> pkt((n_half / 32) * (k_dim / 64) * 2 * INK5_NVFP4_PKT_BYTES);
        auto st = pack_nvfp4_32x64_w13(w13_raw.data(), s13_raw.data(), n_half, k_dim, pkt.data(), pkt.size());
        CHECK(st.has_value(), "pack_nvfp4_32x64_w13 failed");
        CHECK(pkt[0] == 0xA5u, "Gate packet 0 must receive raw even row 0");
        CHECK(pkt[INK5_NVFP4_PKT_BYTES] == 0x5Au, "Up packet 0 must receive raw odd row 1");

        std::vector<uint8_t> w13_out(w13_raw.size(), 0), s13_out(s13_raw.size(), 0);
        st = unpack_nvfp4_32x64_w13(pkt.data(), pkt.size(), n_half, k_dim, w13_out.data(), s13_out.data());
        CHECK(st.has_value(), "unpack_nvfp4_32x64_w13 failed");
        CHECK(w13_out == w13_raw && s13_out == s13_raw, "NVFP4 w13 pack/unpack not bit-exact!");

        auto w2_raw = make_u8_vec(128 * (64 / 2), rng, 0, 255);
        auto s2_raw = make_u8_vec(128 * (64 / 16), rng, 96, 120);
        std::vector<uint8_t> pkt2((128 / 32) * (64 / 64) * INK5_NVFP4_PKT_BYTES);
        CHECK(pack_nvfp4_32x64_w2(w2_raw.data(), s2_raw.data(), 128, 64, pkt2.data(), pkt2.size()).has_value(), "pack w2");
        std::vector<uint8_t> w2_out(w2_raw.size(), 0), s2_out(s2_raw.size(), 0);
        CHECK(unpack_nvfp4_32x64_w2(pkt2.data(), pkt2.size(), 128, 64, w2_out.data(), s2_out.data()).has_value(), "unpack w2");
        CHECK(w2_out == w2_raw && s2_out == s2_raw, "NVFP4 w2 pack/unpack not bit-exact!");
    }

    // 2B. MXFP8 64x64 [1, 32] UE8M0 w13 & w2
    {
        constexpr uint32_t n_half = 64, k_dim = 128;
        auto w13_fp8 = make_u8_vec(2 * n_half * k_dim, rng, 0, 126);
        auto s13_u8  = make_u8_vec(2 * n_half * (k_dim / 32), rng, 113, 117);
        w13_fp8[0] = 0x38u;     // Gate row 0
        w13_fp8[k_dim] = 0x40u; // Up row 0
        std::vector<uint8_t> pkt((n_half / 64) * (k_dim / 64) * 2 * INK5_MXFP8_PKT_BYTES);
        CHECK(pack_mxfp8_64x64_w13(w13_fp8.data(), s13_u8.data(), n_half, k_dim, pkt.data(), pkt.size()).has_value(), "pack mxfp8 w13");
        CHECK(pkt[0] == 0x38u && pkt[INK5_MXFP8_PKT_BYTES] == 0x40u, "MXFP8 even=Gate / odd=Up split mismatch");
        std::vector<uint8_t> w_out(w13_fp8.size(), 0), s_out(s13_u8.size(), 0);
        CHECK(unpack_mxfp8_64x64_w13(pkt.data(), pkt.size(), n_half, k_dim, w_out.data(), s_out.data()).has_value(), "unpack mxfp8 w13");
        CHECK(w_out == w13_fp8 && s_out == s13_u8, "MXFP8 w13 pack/unpack not bit-exact!");

        auto w2_fp8 = make_u8_vec(128 * 64, rng, 0, 126);
        auto s2_u8  = make_u8_vec(128 * 2, rng, 113, 117);
        std::vector<uint8_t> pkt2(2 * INK5_MXFP8_PKT_BYTES);
        CHECK(pack_mxfp8_64x64_w2(w2_fp8.data(), s2_u8.data(), 128, 64, pkt2.data(), pkt2.size()).has_value(), "pack mxfp8 w2");
        std::vector<uint8_t> w2_o(w2_fp8.size(), 0), s2_o(s2_u8.size(), 0);
        CHECK(unpack_mxfp8_64x64_w2(pkt2.data(), pkt2.size(), 128, 64, w2_o.data(), s2_o.data()).has_value(), "unpack mxfp8 w2");
        CHECK(w2_o == w2_fp8 && s2_o == s2_u8, "MXFP8 w2 pack/unpack not bit-exact!");
    }

    // 2C. INT8-g64 64x64 (dense + padded valid_rows + interleaved Gate/Up)
    {
        constexpr uint32_t rows = 128, cols = 128, valid_rows = 100;
        auto bf_raw = make_bf16_vec(rows * cols, rng, 0.5f);
        const auto* bf = reinterpret_cast<const uint16_t*>(bf_raw.data());
        std::vector<uint8_t> pkt((rows / 64) * (cols / 64) * INK5_INT8_G64_PKT_BYTES);
        CHECK(quantize_pack_int8_g64_from_bf16(bf, rows, cols, valid_rows, false, pkt.data(), pkt.size()).has_value(), "int8-g64 pack");
        std::vector<float> deq(rows * cols, 999.0f);
        CHECK(dequantize_int8_g64_to_f32(pkt.data(), pkt.size(), rows, cols, false, deq.data()).has_value(), "int8-g64 deq");
        float max_err = 0.0f;
        for (uint32_t r = 0; r < valid_rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                max_err = std::max(max_err, std::fabs(deq[r * cols + c] - bf16_to_f32(bf[r * cols + c])));
            }
        }
        CHECK(max_err < 0.01f, "INT8-g64 max error too large: {}", max_err);
        for (uint32_t r = valid_rows; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                CHECK(deq[r * cols + c] == 0.0f, "INT8-g64 padded row {} not zero!", r);
            }
        }
    }

    // 2D. W4-g64 64x64
    {
        constexpr uint32_t rows = 64, cols = 128;
        auto bf_raw = make_bf16_vec(rows * cols, rng, 0.7f);
        const auto* bf = reinterpret_cast<const uint16_t*>(bf_raw.data());
        std::vector<uint8_t> pkt((rows / 64) * (cols / 64) * INK5_W4_G64_PKT_BYTES);
        CHECK(quantize_pack_w4_g64_from_bf16(bf, rows, cols, pkt.data(), pkt.size()).has_value(), "w4-g64 pack");
        std::vector<float> deq(rows * cols, 0.0f);
        CHECK(dequantize_w4_g64_to_f32(pkt.data(), pkt.size(), rows, cols, deq.data()).has_value(), "w4-g64 deq");
        float max_err = 0.0f;
        for (size_t i = 0; i < rows * cols; ++i) {
            max_err = std::max(max_err, std::fabs(deq[i] - bf16_to_f32(bf[i])));
        }
        CHECK(max_err < 0.12f, "W4-g64 max error too large: {}", max_err);
    }

    // 2E. Arena 3 Row-Wide INT8 Mirror from NVFP4 (verifying even=Gate / odd=Up split!)
    {
        constexpr uint32_t rows = 128, cols = 128; // n_half = 64
        auto w_raw = make_u8_vec(rows * (cols / 2), rng, 0, 255);
        auto s_raw = make_u8_vec(rows * (cols / 16), rng, 108, 118);
        const float outer_scale = 0.25f / 2688.0f;

        std::vector<uint8_t> dst(rows * cols + rows * sizeof(float), 0);
        CHECK(quantize_pack_arena3_row_wide_from_nvfp4(
                  w_raw.data(), s_raw.data(), outer_scale, rows, cols, true, dst.data(), dst.size())
                  .has_value(),
              "arena3 pack");
        std::vector<float> deq(rows * cols, 0.0f);
        CHECK(dequantize_arena3_row_wide_to_f32(dst.data(), dst.size(), rows, cols, deq.data()).has_value(), "arena3 deq");

        // Compare output row r (Gate) against raw row 2*r, and output row 64+r (Up) against raw row 2*r+1
        float max_err = 0.0f;
        for (uint32_t out_r = 0; out_r < rows; ++out_r) {
            const uint32_t src_r = (out_r < 64) ? (2u * out_r) : (2u * (out_r - 64) + 1u);
            for (uint32_t b = 0; b < cols / 16; ++b) {
                const float sc = fp8_e4m3fn_to_f32(s_raw[src_r * (cols / 16) + b]) * outer_scale;
                for (uint32_t j = 0; j < 8; ++j) {
                    const uint8_t byte = w_raw[src_r * (cols / 2) + b * 8 + j];
                    const float ref0 = fp4_e2m1_to_f32(byte & 0xFu) * sc;
                    const float ref1 = fp4_e2m1_to_f32((byte >> 4) & 0xFu) * sc;
                    max_err = std::max(max_err, std::fabs(deq[out_r * cols + b * 16 + j * 2 + 0] - ref0));
                    max_err = std::max(max_err, std::fabs(deq[out_r * cols + b * 16 + j * 2 + 1] - ref1));
                }
            }
        }
        CHECK(max_err < 0.002f, "Arena 3 row-wide INT8 max error too large: {}", max_err);
        CHECK(!quantize_pack_arena3_row_wide_from_nvfp4(
                   w_raw.data(), s_raw.data(), std::numeric_limits<float>::infinity(),
                   rows, cols, true, dst.data(), dst.size())
                   .has_value(),
              "Arena 3 pack must reject non-finite outer_scale");
    }

    fmt::print("[PASS] test_packet_roundtrips\n");
}

// -----------------------------------------------------------------------------
// Test 3: End-to-End Synthetic 24-Layer / 48-Visit Mini-Fixture Pack + Load + Corrupt Test
// -----------------------------------------------------------------------------
void test_synthetic_end_to_end() {
    const std::string tmp_dir = fmt::format("/tmp/octoling_test_ink5_{}", static_cast<long>(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // Exact 24-layer topology (L0-L5 Pre, L6-L17 Core x3, L18-L23 Coda; L5/11/17/23 Global; L0-19 NVFP4, L20-23 MXFP8)
    // with tiny dims (d_model=128, d_ff=64, E=2, vocab=384, unpadded=320, special=304..319) so full pack takes <200ms!
    constexpr uint32_t D = 128, D_FF = 64, E = 2, Q_DIM = 128, KV_DIM = 64, WR_DIM = 64;
    constexpr uint32_t VOCAB = 384, UNPADDED = 320, PADDED_LM = 384;

    // 1. config.json
    {
        std::ofstream ofs(tmp_dir + "/config.json");
        ofs << R"({
  "dtype": "bfloat16",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "eos_token_id": 310,
  "text_config": {
    "hidden_size": 128,
    "num_hidden_layers": 24,
    "vocab_size": 384,
    "unpadded_vocab_size": 320,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "d_rel": 16,
    "rel_extent": 64,
    "sliding_window_size": 1024,
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 2,
    "num_experts_per_tok": 2,
    "intermediate_size": 64,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "final_logit_softcapping": 30.0,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 16}
  },
  "vision_config": {"num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 2, "native_patch_size": 20},
  "mtp_config": {
    "hidden_size": 128, "num_hidden_layers": 3, "intermediate_size": 128,
    "local_layer_ids": [0, 2], "block_size": 8, "markov_rank": 64,
    "target_layer_ids": [5, 23, 41, 48]
  }
})";
    }
    {
        std::ofstream ofs(tmp_dir + "/hf_quant_config.json");
        ofs << R"({"quant_method":"inkling2"})";
    }

    // 2. Synthetic main safetensors + mtp.safetensors
    std::mt19937 rng(12345);
    std::vector<SynthTensor> main_tensors;
    auto push_bf16 = [&](std::string name, std::vector<uint32_t> shp) {
        size_t n = 1; for (auto d : shp) n *= d;
        main_tensors.push_back({std::move(name), "BF16", std::move(shp), make_bf16_vec(n, rng)});
    };
    auto push_f32 = [&](std::string name, std::vector<uint32_t> shp, float lo = -0.5f, float hi = 0.5f) {
        size_t n = 1; for (auto d : shp) n *= d;
        main_tensors.push_back({std::move(name), "F32", std::move(shp), make_f32_vec(n, rng, lo, hi)});
    };

    push_bf16("model.llm.embed.weight", {VOCAB, D});
    push_bf16("model.llm.embed_norm.weight", {D});
    push_bf16("model.llm.norm.weight", {D});
    // Populate unembed with NON-ZERO values even in padding rows [320..383] to prove packer zeroes them!
    {
        auto u = make_bf16_vec(VOCAB * D, rng, 0.4f);
        auto* p = reinterpret_cast<uint16_t*>(u.data());
        for (uint32_t r = UNPADDED; r < VOCAB; ++r) {
            for (uint32_t c = 0; c < D; ++c) p[r * D + c] = f32_to_bf16(0.75f);
        }
        main_tensors.push_back({"model.llm.unembed.weight", "BF16", {VOCAB, D}, std::move(u)});
    }

    // AttnRes & Cross-Pass Queries
    for (uint32_t i = 0; i < 23; ++i) {
        const bool is_g = (i == 4 || i == 10 || i == 16 || i == 22);
        push_f32(fmt::format("model.llm.attn_res.attn_queries.{}", i),
                 is_g ? std::vector<uint32_t>{3, D} : std::vector<uint32_t>{D});
    }
    for (uint32_t i = 0; i < 24; ++i) {
        push_f32(fmt::format("model.llm.attn_res.mlp_queries.{}", i), {D});
    }
    push_f32("model.llm.attn_res.output_query", {D});
    push_f32("model.llm.middle_cycle_cross_pass_queries", {24, D});
    push_f32("model.llm.middle_cycle_cross_pass_kv_queries", {24, D});

    // 24 Physical LLM Layers
    for (uint32_t l = 0; l < 24; ++l) {
        const std::string pfx = fmt::format("model.llm.layers.{}", l);
        const bool is_g = (l == 5 || l == 11 || l == 17 || l == 23);
        const bool is_c = (l >= 6 && l < 18);

        if (is_g) {
            push_bf16(pfx + ".q_input_norm.weight", {D});
            push_bf16(pfx + ".k_input_norm.weight", {D});
            push_bf16(pfx + ".v_input_norm.weight", {D});
            push_bf16(pfx + ".attn.k_sconv.static_w", {4, KV_DIM});
            push_bf16(pfx + ".attn.k_sconv.weight_proj", {8, D});
            push_bf16(pfx + ".attn.v_sconv.static_w", {4, KV_DIM});
            push_bf16(pfx + ".attn.v_sconv.weight_proj", {8, D});
        } else {
            push_bf16(pfx + ".attn_norm.weight", {D});
            push_bf16(pfx + ".attn.k_sconv.weight", {KV_DIM, 1, 4});
            push_bf16(pfx + ".attn.v_sconv.weight", {KV_DIM, 1, 4});
        }
        push_bf16(pfx + ".mlp_norm.weight", {D});
        push_bf16(pfx + ".attn_sconv.weight", {D, 1, 4});
        push_bf16(pfx + ".mlp_sconv.weight", {D, 1, 4});
        push_bf16(pfx + ".attn.wq_du.weight", {Q_DIM, D});
        push_bf16(pfx + ".attn.gate_attn.weight", {Q_DIM, D});
        push_bf16(pfx + ".attn.wk_dv.weight", {KV_DIM, D});
        push_bf16(pfx + ".attn.wv_dv.weight", {KV_DIM, D});
        push_bf16(pfx + ".attn.wo_ud.weight", {D, Q_DIM});
        push_bf16(pfx + ".attn.wr_du.weight", {WR_DIM, D});
        push_bf16(pfx + ".attn.q_l2_clip.scale", {4, 32});
        push_bf16(pfx + ".attn.rel_l2_clip.scale", {4, 16});
        push_bf16(pfx + ".attn.rel_logits_proj.proj", {16, 64});
        push_bf16(pfx + ".attn.attn_sink_proj.weight", {4, D});
        push_bf16(pfx + ".mlp.gate.weight", {E, D});
        push_f32(pfx + ".mlp.gate.bias", {E});

        if (is_c) {
            for (std::string_view c : {"attn", "k", "v", "mlp"}) {
                push_bf16(fmt::format("{}.controllers.{}.down_weight", pfx, c), {16, 2 * D});
                push_bf16(fmt::format("{}.controllers.{}.forget_weight", pfx, c), {D, 16});
                push_bf16(fmt::format("{}.controllers.{}.gain_weight", pfx, c), {D, 16});
            }
        }

        if (l < 20) {
            // NVFP4 experts
            main_tensors.push_back({pfx + ".mlp.experts.w13_weight", "U8", {E, 2 * D_FF, D / 2},
                                    make_u8_vec(E * 2 * D_FF * (D / 2), rng, 0, 255)});
            main_tensors.push_back({pfx + ".mlp.experts.w13_weight_scale", "F8_E4M3", {E, 2 * D_FF, D / 16},
                                    make_u8_vec(E * 2 * D_FF * (D / 16), rng, 108, 118)});
            push_f32(pfx + ".mlp.experts.w13_weight_amax", {E}, 0.1f, 0.3f);
            {
                std::vector<uint8_t> d_b(4);
                const float dval = 2688.0f;
                std::memcpy(d_b.data(), &dval, 4);
                main_tensors.push_back({pfx + ".mlp.experts.w13_weight_outer_scale_denominator", "F32", {1}, d_b});
            }
            main_tensors.push_back({pfx + ".mlp.experts.w2_weight", "U8", {E, D, D_FF / 2},
                                    make_u8_vec(E * D * (D_FF / 2), rng, 0, 255)});
            main_tensors.push_back({pfx + ".mlp.experts.w2_weight_scale", "F8_E4M3", {E, D, D_FF / 16},
                                    make_u8_vec(E * D * (D_FF / 16), rng, 108, 118)});
            push_f32(pfx + ".mlp.experts.w2_weight_amax", {E}, 0.1f, 0.3f);
            {
                std::vector<uint8_t> d_b(4);
                const float dval = 2688.0f;
                std::memcpy(d_b.data(), &dval, 4);
                main_tensors.push_back({pfx + ".mlp.experts.w2_weight_outer_scale_denominator", "F32", {1}, d_b});
            }
        } else {
            // MXFP8 experts
            main_tensors.push_back({pfx + ".mlp.experts.w13_weight", "F8_E4M3", {E, 2 * D_FF, D},
                                    make_u8_vec(E * 2 * D_FF * D, rng, 0, 126)});
            main_tensors.push_back({pfx + ".mlp.experts.w13_weight_scale", "U8", {E, 2 * D_FF, D / 32},
                                    make_u8_vec(E * 2 * D_FF * (D / 32), rng, 113, 116)});
            main_tensors.push_back({pfx + ".mlp.experts.w2_weight", "F8_E4M3", {E, D, D_FF},
                                    make_u8_vec(E * D * D_FF, rng, 0, 126)});
            main_tensors.push_back({pfx + ".mlp.experts.w2_weight_scale", "U8", {E, D, D_FF / 32},
                                    make_u8_vec(E * D * (D_FF / 32), rng, 113, 116)});
        }
    }
    // Minimal Vision Tower tensors
    push_bf16("model.visual.backbone.embeddings.patch_embedding.weight", {64, 1200});
    push_bf16("model.visual.proj_out.weight", {D, 64});
    write_safetensors_file(tmp_dir + "/model-00001-of-00001.safetensors", main_tensors);

    // 3. Synthetic mtp.safetensors
    std::vector<SynthTensor> mtp_tensors;
    auto push_mtp = [&](std::string name, std::vector<uint32_t> shp) {
        size_t n = 1; for (auto d : shp) n *= d;
        mtp_tensors.push_back({std::move(name), "BF16", std::move(shp), make_bf16_vec(n, rng)});
    };
    push_mtp("fuse_weight", {4, 4});
    push_mtp("mask_embed", {D});
    push_mtp("norm.weight", {D});
    for (uint32_t i = 0; i < 3; ++i) {
        const std::string p = fmt::format("layers.{}", i);
        push_mtp(p + ".dflare_norm.weight", {D});
        push_mtp(p + ".input_layernorm.weight", {D});
        push_mtp(p + ".post_attention_layernorm.weight", {D});
        push_mtp(p + ".self_attn.q_norm.weight", {32});
        push_mtp(p + ".self_attn.k_norm.weight", {32});
        push_mtp(p + ".self_attn.k_norm_ctx.weight", {32});
        push_mtp(p + ".self_attn.q_proj.weight", {Q_DIM, D});
        push_mtp(p + ".self_attn.k_proj.weight", {KV_DIM, D});
        push_mtp(p + ".self_attn.v_proj.weight", {KV_DIM, D});
        push_mtp(p + ".self_attn.k_proj_ctx.weight", {KV_DIM, D});
        push_mtp(p + ".self_attn.v_proj_ctx.weight", {KV_DIM, D});
        push_mtp(p + ".self_attn.o_proj.weight", {D, Q_DIM});
        push_mtp(p + ".mlp.gate_proj.weight", {D, D});
        push_mtp(p + ".mlp.up_proj.weight", {D, D});
        push_mtp(p + ".mlp.down_proj.weight", {D, D});
    }
    push_mtp("markov_head.dflare_norm.weight", {D});
    push_mtp("markov_head.markov_w1.weight", {VOCAB, 64});
    push_mtp("markov_head.rnn_proj.weight", {192, 384});
    push_mtp("markov_head.rnn_proj.bias", {192});
    push_mtp("markov_head.hidden_out.weight", {D, 64});
    push_mtp("markov_head.hidden_out.bias", {D});
    write_safetensors_file(tmp_dir + "/mtp.safetensors", mtp_tensors);

    // --- Pack & Verify Case A: exact ---
    const std::string exact_path = tmp_dir + "/mini_exact.ink5";
    {
        Ink5PackOptions opt{};
        opt.model_dir          = tmp_dir;
        opt.output_path        = exact_path;
        opt.profile            = PrecisionProfile::Exact;
        opt.compute_arena_crcs = true;
        opt.verify_after_write = true;
        opt.num_threads        = 4;
        auto st = pack_hf_to_ink5(opt);
        CHECK(st.has_value(), "pack exact failed: {}", st ? "" : st.error().message);
        if (st) {
            Ink5LoadOptions lopt{};
            lopt.mlock_arena0        = true; // exercises graceful mlock
            lopt.verify_crc          = true;
            lopt.verify_arena_crcs   = true;
            lopt.expected_config_dir = tmp_dir;
            auto loaded = Ink5Loader::open(exact_path, lopt);
            CHECK(loaded.has_value(), "load exact failed: {}", loaded ? "" : loaded.error().message);
            if (loaded) {
                CHECK(loaded->profile() == PrecisionProfile::Exact, "Expected exact profile");
                CHECK(loaded->has_arena(0) && loaded->has_arena(1) && loaded->has_arena(2) && !loaded->has_arena(3),
                      "Exact arenas 0..2 present, 3 absent");
                // Verify LM Head padding rows [UNPADDED..PADDED_LM) are identically 0 in BF16!
                const auto* lm_rec = loaded->find_record("model.llm.unembed.weight");
                CHECK(lm_rec != nullptr, "Missing LM head record");
                if (lm_rec) {
                    const auto* lm_bf = reinterpret_cast<const uint16_t*>(loaded->tensor_host_ptr(*lm_rec));
                    bool pad_all_zero = true;
                    for (uint32_t r = UNPADDED; r < PADDED_LM; ++r) {
                        for (uint32_t c = 0; c < D; ++c) {
                            if (lm_bf[r * D + c] != 0) pad_all_zero = false;
                        }
                    }
                    CHECK(pad_all_zero, "Exact LM Head rows >= unpadded_vocab_size must be zero!");
                }
                // Verify outer_scale == amax / 2688.0 on L0
                const auto* os_rec = loaded->find_record("model.llm.layers.0.mlp.experts.w13_outer_scale");
                const auto* am_rec = loaded->find_record("model.llm.layers.0.mlp.experts.w13_weight_amax");
                CHECK(os_rec != nullptr && am_rec != nullptr, "Missing L0 outer_scale / amax");
                if (os_rec && am_rec) {
                    const auto* os = reinterpret_cast<const float*>(loaded->tensor_host_ptr(*os_rec));
                    const auto* am = reinterpret_cast<const float*>(loaded->tensor_host_ptr(*am_rec));
                    CHECK(std::fabs(os[0] - am[0] / 2688.0f) < 1e-8f, "outer_scale != amax / 2688.0");
                }
            }
        }
    }

    // --- Pack & Verify Case B: turbo-safe + Arena 3 INT8 Mirror + DSpark W4 + Top-32k ---
    const std::string turbo_path = tmp_dir + "/mini_turbo_a3.ink5";
    {
        Ink5PackOptions opt{};
        opt.model_dir           = tmp_dir;
        opt.output_path         = turbo_path;
        opt.profile             = PrecisionProfile::TurboSafe;
        opt.prefill_int8_mirror = true;
        opt.dspark_w4           = true;
        opt.compute_arena_crcs  = true;
        opt.verify_after_write  = true;
        opt.num_threads         = 4;
        auto st = pack_hf_to_ink5(opt);
        CHECK(st.has_value(), "pack turbo-safe+A3 failed: {}", st ? "" : st.error().message);
        if (st) {
            Ink5LoadOptions lopt{};
            lopt.mlock_arena0        = false;
            lopt.verify_crc          = true;
            lopt.verify_arena_crcs   = true;
            lopt.expected_config_dir = tmp_dir;
            auto loaded = Ink5Loader::open(turbo_path, lopt);
            CHECK(loaded.has_value(), "load turbo-safe+A3 failed");
            if (loaded) {
                CHECK(loaded->profile() == PrecisionProfile::TurboSafe, "Expected turbo-safe profile");
                CHECK(loaded->has_arena(0) && loaded->has_arena(1) && loaded->has_arena(2) && loaded->has_arena(3),
                      "All 4 arenas present");

                // Verify Arena 3 emits distinct 3A (Prelude), 3B (Core), 3C (Coda) subregions
                bool has_3a = false, has_3b = false, has_3c = false;
                for (uint32_t s = 0; s < loaded->header().num_subregions; ++s) {
                    const auto& sr = loaded->header().subregions[s];
                    if (sr.arena_id == INK5_ARENA_3_INT8_MIRROR) {
                        if (sr.subregion_id == INK5_SUB_3A_PRELUDE_MIRROR) has_3a = true;
                        if (sr.subregion_id == INK5_SUB_3B_CORE_MIRROR)    has_3b = true;
                        if (sr.subregion_id == INK5_SUB_3C_CODA_MIRROR)    has_3c = true;
                    }
                }
                CHECK(has_3a && has_3b && has_3c, "Arena 3 must emit 3A, 3B, and 3C subregions");

                // Verify noexcept move ctor & move assign preserve record_index_ lookup
                Ink5Loader moved_ctor(std::move(*loaded));
                CHECK(moved_ctor.is_open() && !loaded->is_open(), "Move ctor ownership transfer failed");
                CHECK(moved_ctor.find_record("mtp.derived.top32k_remap_lut") != nullptr,
                      "Move ctor broke find_record()");
                Ink5Loader moved_assign;
                moved_assign = std::move(moved_ctor);
                CHECK(moved_assign.is_open() && !moved_ctor.is_open(), "Move assign ownership transfer failed");
                *loaded = std::move(moved_assign);
                CHECK(loaded->is_open() && loaded->find_record("model.llm.unembed.weight") != nullptr,
                      "Move assign broke find_record()");

                // Check Top-32k remap LUT pins all special tokens [304..319] and has zero IDs >= 320!
                const auto* lut_rec = loaded->find_record("mtp.derived.top32k_remap_lut");
                const auto* bmp_rec = loaded->find_record("mtp.derived.top32k_bitmap");
                CHECK(lut_rec != nullptr && bmp_rec != nullptr, "Missing derived Top-32k LUT/bitmap");
                if (lut_rec && bmp_rec) {
                    const auto* lut = reinterpret_cast<const uint32_t*>(loaded->tensor_host_ptr(*lut_rec));
                    const auto* bmp = reinterpret_cast<const uint32_t*>(loaded->tensor_host_ptr(*bmp_rec));
                    const uint32_t n_lut = lut_rec->shape[0];
                    bool all_valid = true;
                    for (uint32_t i = 0; i < n_lut; ++i) {
                        if (lut[i] >= UNPADDED) all_valid = false;
                        if (((bmp[lut[i] >> 5] >> (lut[i] & 31u)) & 1u) == 0u) all_valid = false;
                    }
                    CHECK(all_valid, "Top-32k LUT contained invalid ID >= unpadded_vocab_size or bitmap mismatch");
                    // All special tokens [304..319] must be set in bitmap!
                    bool all_special_pinned = true;
                    for (uint32_t sid = 304; sid < 320; ++sid) {
                        if (((bmp[sid >> 5] >> (sid & 31u)) & 1u) == 0u) all_special_pinned = false;
                    }
                    CHECK(all_special_pinned, "Not all special tokens pinned in Top-32k bitmap!");
                }

                // Resolve all 48 LayerDescriptors + Ink5GlobalDescriptor (default mode 1 verified #50: {V4,V22,V40}+norm)
                const std::array<GPUAddress, 4> bases = {0x100000000ULL, 0x200000000ULL, 0x300000000ULL, 0x400000000ULL};
                auto descs_def = loaded->resolve_gpu_descriptors(bases, 0x500000000ULL);
                CHECK(descs_def.has_value(), "resolve_gpu_descriptors(default mode 1) failed");
                if (descs_def) {
                    int n_swa = 0, n_glob = 0, n_3in = 0, n_ctrl = 0, n_dyn = 0, n_a3 = 0;
                    for (uint32_t v = 0; v < 48; ++v) {
                        const auto& d = descs_def->layers[v];
                        CHECK(d.visit_idx == v, "visit_idx mismatch at {}", v);
                        if (d.is_global) {
                            ++n_glob;
                            CHECK(d.va_attn_norm == 0 && d.va_q_input_norm != 0 && d.va_k_sconv_proj != 0,
                                  "Global layer V{} norm/sconv VA invariant failed", v);
                        } else {
                            ++n_swa;
                            CHECK(d.va_attn_norm != 0 && d.va_q_input_norm == 0 && d.va_k_sconv_proj == 0,
                                  "Local layer V{} norm/sconv VA invariant failed", v);
                        }
                        if (d.is_3_input) ++n_3in;
                        if (d.has_controllers) {
                            ++n_ctrl;
                            CHECK(d.va_ctrl_attn_down != 0 && d.va_cross_pass_kv_q != 0,
                                  "Core P2/P3 V{} missing controllers/cross-pass VA", v);
                        } else {
                            CHECK(d.va_ctrl_attn_down == 0 && d.va_cross_pass_kv_q == 0,
                                  "Non-P2/P3 V{} must have 0 controller VA", v);
                        }
                        if (d.is_dynamic_kv_sconv) ++n_dyn;
                        if (d.va_arena3_w13_int8 != 0) ++n_a3;
                    }
                    CHECK(n_swa == 40 && n_glob == 8, "Expected 40 SWA / 8 Global, got {}/{}", n_swa, n_glob);
                    CHECK(n_3in == 28 && n_ctrl == 24 && n_dyn == 8, "Expected 28 3-in / 24 ctrl / 8 dyn");
                    CHECK(n_a3 == 44, "Expected 44 NVFP4 visits with Arena 3 mirror, got {}", n_a3);
                    CHECK(descs_def->layers[0].va_attn_res_attn_q == 0 && descs_def->layers[0].attn_res_query_idx == -1,
                          "L0 must skip attn_res_attn_q");
                    CHECK(descs_def->layers[4].dspark_tap_slot == 0 &&
                          descs_def->layers[22].dspark_tap_slot == 1 &&
                          descs_def->layers[40].dspark_tap_slot == 2 &&
                          descs_def->layers[5].dspark_tap_slot == -1 &&
                          descs_def->global.dspark_post_norm_tap_slot == 3,
                          "Default mode 1 DSpark tap slots mismatch");
                    CHECK(descs_def->global.va_mtp_top32k_head != 0 && descs_def->global.va_mtp_fuse_weight != 0 &&
                          descs_def->global.mtp_layers[0].weight_format == INK5_FMT_W4_G64_PKT_64x64,
                          "DSpark turbo-safe W4 descriptor fields mismatch");
                }

                // Explicit mode 0 override verification ({V5, V23, V41} + post-norm 3)
                auto descs0 = loaded->resolve_gpu_descriptors(bases, 0x500000000ULL, 0u);
                CHECK(descs0.has_value() &&
                      descs0->layers[5].dspark_tap_slot == 0 &&
                      descs0->layers[23].dspark_tap_slot == 1 &&
                      descs0->layers[41].dspark_tap_slot == 2 &&
                      descs0->global.dspark_post_norm_tap_slot == 3,
                      "Mode 0 DSpark tap slots mismatch");

                // Varloop N=3 matches default mode 1 ({V4, V22, V40}); N=5 disables all taps (-1)!
                auto vl3 = loaded->resolve_varloop_descriptors(3, bases);
                CHECK(vl3.has_value() && vl3->size() == 48 &&
                      (*vl3)[4].dspark_tap_slot == 0 && (*vl3)[22].dspark_tap_slot == 1 &&
                      (*vl3)[40].dspark_tap_slot == 2,
                      "Varloop N=3 tap slots mismatch");
                auto vl = loaded->resolve_varloop_descriptors(5, bases);
                CHECK(vl.has_value() && vl->size() == 72, "Varloop N=5 expected 72 visits");
                if (vl) {
                    bool all_taps_off = true;
                    for (const auto& d : *vl) {
                        if (d.dspark_tap_slot != -1) all_taps_off = false;
                    }
                    CHECK(all_taps_off, "Varloop N!=3 must disable all DSpark tap slots!");
                }
            }
        }
    }

    // --- CRC-64 Tamper / Corruption Detection Test ---
    {
        const std::string corrupt_path = tmp_dir + "/corrupt.ink5";
        std::filesystem::copy_file(exact_path, corrupt_path, std::filesystem::copy_options::overwrite_existing);
        // Flip 1 bit inside Manifest (offset 16384 + 16)
        {
            std::fstream fs(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(static_cast<std::streamoff>(kInk5HeaderPageBytes + 16));
            char b = 0;
            fs.read(&b, 1);
            b ^= 0x01;
            fs.seekp(static_cast<std::streamoff>(kInk5HeaderPageBytes + 16));
            fs.write(&b, 1);
        }
        Ink5LoadOptions lopt{};
        lopt.mlock_arena0 = false;
        lopt.verify_crc   = true;
        auto bad = Ink5Loader::open(corrupt_path, lopt);
        CHECK(!bad.has_value(), "Corrupted Manifest must fail CRC-64 check!");
    }

    // --- Untrusted Manifest Bounds / Non-NUL Name / Missing MTP Record Tests (#54) ---
    {
        // 1) Non-NUL-terminated rec.name (with verify_crc=false to directly exercise memchr guard)
        const std::string nonul_path = tmp_dir + "/corrupt_nonul.ink5";
        std::filesystem::copy_file(exact_path, nonul_path, std::filesystem::copy_options::overwrite_existing);
        {
            std::fstream fs(nonul_path, std::ios::in | std::ios::out | std::ios::binary);
            std::array<char, 80> junk{};
            junk.fill('A');
            fs.seekp(static_cast<std::streamoff>(kInk5HeaderPageBytes));
            fs.write(junk.data(), static_cast<std::streamsize>(junk.size()));
        }
        Ink5LoadOptions lopt{};
        lopt.mlock_arena0 = false;
        lopt.verify_crc   = false;
        auto bad = Ink5Loader::open(nonul_path, lopt);
        CHECK(!bad.has_value(), "Non-NUL-terminated record name must be rejected!");
    }
    {
        // 2) Overflowing rec.byte_size = UINT64_MAX (with verify_crc=false)
        const std::string ovf_path = tmp_dir + "/corrupt_ovf.ink5";
        std::filesystem::copy_file(exact_path, ovf_path, std::filesystem::copy_options::overwrite_existing);
        {
            std::fstream fs(ovf_path, std::ios::in | std::ios::out | std::ios::binary);
            Ink5TensorRecord rec{};
            fs.seekg(static_cast<std::streamoff>(kInk5HeaderPageBytes));
            fs.read(reinterpret_cast<char*>(&rec), sizeof(rec));
            rec.arena_offset = 128;
            rec.byte_size    = UINT64_MAX;
            fs.seekp(static_cast<std::streamoff>(kInk5HeaderPageBytes));
            fs.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        }
        Ink5LoadOptions lopt{};
        lopt.mlock_arena0 = false;
        lopt.verify_crc   = false;
        auto bad = Ink5Loader::open(ovf_path, lopt);
        CHECK(!bad.has_value(), "Overflowing record byte_size must be rejected!");
    }
    {
        // 3) Missing required MTP tensor when INK5_FLAG_HAS_DSPARK_MTP is set must fail resolve_gpu_descriptors
        const std::string nomtp_path = tmp_dir + "/corrupt_missing_mtp.ink5";
        std::filesystem::copy_file(turbo_path, nomtp_path, std::filesystem::copy_options::overwrite_existing);
        {
            std::fstream fs(nomtp_path, std::ios::in | std::ios::out | std::ios::binary);
            Ink5FileHeader hdr{};
            fs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            for (uint32_t i = 0; i < hdr.manifest_record_count; ++i) {
                Ink5TensorRecord rec{};
                const auto off = static_cast<std::streamoff>(kInk5HeaderPageBytes + i * sizeof(Ink5TensorRecord));
                fs.seekg(off);
                fs.read(reinterpret_cast<char*>(&rec), sizeof(rec));
                if (std::strcmp(rec.name, "mtp.fuse_weight") == 0) {
                    rec.name[0] = 'X';
                    fs.seekp(off);
                    fs.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
                    break;
                }
            }
        }
        Ink5LoadOptions lopt{};
        lopt.mlock_arena0 = false;
        lopt.verify_crc   = false;
        auto loaded = Ink5Loader::open(nomtp_path, lopt);
        CHECK(loaded.has_value(), "Opening renamed-MTP fixture with verify_crc=false should succeed");
        if (loaded) {
            const std::array<GPUAddress, 4> bases = {0x100000000ULL, 0x200000000ULL, 0x300000000ULL, 0x400000000ULL};
            auto descs = loaded->resolve_gpu_descriptors(bases, 0x500000000ULL);
            CHECK(!descs.has_value(), "Missing MTP record must fail resolve_gpu_descriptors (no silent va=0)!");
        }
    }
    {
        // 4) Zero outer_scale_denominator in checkpoint must fail pack_hf_to_ink5 cleanly without leaving temp file
        for (auto& t : main_tensors) {
            if (t.name == "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator") {
                const float zero = 0.0f;
                std::memcpy(t.bytes.data(), &zero, sizeof(float));
                break;
            }
        }
        write_safetensors_file(tmp_dir + "/model-00001-of-00001.safetensors", main_tensors);
        const std::string bad_out = tmp_dir + "/should_not_exist.ink5";
        Ink5PackOptions opt{};
        opt.model_dir           = tmp_dir;
        opt.output_path         = bad_out;
        opt.profile             = PrecisionProfile::TurboSafe;
        opt.prefill_int8_mirror = true;
        auto res = pack_hf_to_ink5(opt);
        CHECK(!res.has_value(), "Zero NVFP4 outer_scale_denominator must be rejected!");
        CHECK(!std::filesystem::exists(bad_out), "Failed pack must not create final output file!");
    }

    std::filesystem::remove_all(tmp_dir);
    fmt::print("[PASS] test_synthetic_end_to_end\n");
}

// -----------------------------------------------------------------------------
// Test 4: Fast --dry-run Against Real `model/` Checkpoint (If Accessible)
// -----------------------------------------------------------------------------
void test_real_checkpoint_dry_run() {
    const std::string model_dir = OCTOLING_SOURCE_DIR "/model";
    if (!std::filesystem::exists(model_dir + "/config.json") ||
        !std::filesystem::exists(model_dir + "/model-00001-of-00001.safetensors")) {
        fmt::print("[SKIP] test_real_checkpoint_dry_run (model/ not accessible)\n");
        return;
    }

    // 4A. exact dry-run
    {
        Ink5PackOptions opt{};
        opt.model_dir = model_dir;
        opt.profile   = PrecisionProfile::Exact;
        opt.dry_run   = true;
        auto res = pack_hf_to_ink5(opt);
        CHECK(res.has_value(), "Real model/ exact dry-run failed: {}", res ? "" : res.error().message);
        if (res) {
            const auto& h = res->header;
            CHECK(h.manifest_record_count == 1290, "Expected 1290 exact records, got {}", h.manifest_record_count);
            CHECK(h.arenas[0].byte_length == 3855073280ULL, "Arena 0 exact mismatch: {}", h.arenas[0].byte_length);
            CHECK(h.arenas[1].byte_length == 15670444032ULL, "Arena 1 exact mismatch: {}", h.arenas[1].byte_length);
            CHECK(h.arenas[2].byte_length == 636518400ULL, "Arena 2 exact mismatch: {}", h.arenas[2].byte_length);
            CHECK(h.total_file_bytes == 20162248704ULL, "Total exact file bytes mismatch: {}", h.total_file_bytes);
            CHECK(res->prelude_boot_bytes == 4694605824ULL, "Exact prelude boot mismatch: {}", res->prelude_boot_bytes);
        }
    }

    // 4B. turbo-safe + Arena 3 INT8 Mirror dry-run
    {
        Ink5PackOptions opt{};
        opt.model_dir           = model_dir;
        opt.profile             = PrecisionProfile::TurboSafe;
        opt.prefill_int8_mirror = true;
        opt.dspark_w4           = true;
        opt.dry_run             = true;
        auto res = pack_hf_to_ink5(opt);
        CHECK(res.has_value(), "Real model/ turbo-safe+A3 dry-run failed: {}", res ? "" : res.error().message);
        if (res) {
            const auto& h = res->header;
            CHECK(h.manifest_record_count == 1333, "Expected 1333 turbo-safe+A3 records, got {}", h.manifest_record_count);
            CHECK(h.arenas[0].byte_length == 2458484736ULL, "Arena 0 turbo-safe mismatch: {}", h.arenas[0].byte_length);
            CHECK(h.arenas[1].byte_length == 15670444032ULL, "Arena 1 turbo-safe mismatch: {}", h.arenas[1].byte_length);
            CHECK(h.arenas[2].byte_length == 636518400ULL, "Arena 2 turbo-safe mismatch: {}", h.arenas[2].byte_length);
            CHECK(h.arenas[3].byte_length == 20431503360ULL, "Arena 3 mirror mismatch: {}", h.arenas[3].byte_length);
            CHECK(h.total_file_bytes == 39197163520ULL, "Total turbo-safe+A3 bytes mismatch: {}", h.total_file_bytes);
        }
    }

    fmt::print("[PASS] test_real_checkpoint_dry_run\n");
}

} // namespace

int main() {
    test_crypto_and_scalars();
    test_packet_roundtrips();
    test_synthetic_end_to_end();
    test_real_checkpoint_dry_run();

    if (g_failures > 0) {
        fmt::print(stderr, "test_ink5 FAILED ({} failures)\n", g_failures);
        return 1;
    }
    fmt::print("test_ink5 ALL PASSED!\n");
    return 0;
}
