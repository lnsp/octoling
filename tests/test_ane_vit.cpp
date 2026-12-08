#include "octoling/ane_vit.hpp"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

using namespace octoling;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

uint16_t f32_to_bf16(float x) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

float f16_to_f32(uint16_t h) noexcept {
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

ImageInput make_synthetic_image(uint32_t w, uint32_t h, uint32_t ch = 3) {
    ImageInput img;
    img.width = w;
    img.height = h;
    img.channels = ch;
    img.pixels.resize(size_t(w) * size_t(h) * ch);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (size_t(y) * w + x) * ch;
            img.pixels[idx + 0] = static_cast<uint8_t>((x * 255u) / std::max(w - 1u, 1u));
            img.pixels[idx + 1] = static_cast<uint8_t>((y * 255u) / std::max(h - 1u, 1u));
            img.pixels[idx + 2] = static_cast<uint8_t>(((x + y) * 127u) / std::max(w + h - 2u, 1u));
            if (ch == 4) img.pixels[idx + 3] = 255u;
        }
    }
    return img;
}

void test_vit_constants_and_bucket_selection() {
    std::printf("[TEST] Vision Tower ground-truth constants & 4-bucket selection...\n");

    static_assert(kVitPatchSize == 20u);
    static_assert(kVitPatchDim == 1200u);
    static_assert(kVitHiddenDim == 1024u);
    static_assert(kVitNumLayers == 23u);
    static_assert(kVitNumHeads == 16u);
    static_assert(kVitHeadDim == 64u);
    static_assert(kVitMlpDim == 4096u);
    static_assert(kVitPosEmbGrid == 32u);
    static_assert(kVitMergeSize == 2u);
    static_assert(kVitProjHiddenDim == 4096u);
    static_assert(kVitOutDim == 2304u);
    static_assert(kVitNumCheckptTensors == 422u);

    CHECK(select_vit_bucket(4) == VitBucket::P256, "4 patches -> P256");
    CHECK(select_vit_bucket(256) == VitBucket::P256, "256 patches -> P256");
    CHECK(select_vit_bucket(257) == VitBucket::P1024, "257 patches -> P1024");
    CHECK(select_vit_bucket(1024) == VitBucket::P1024, "1024 patches -> P1024");
    CHECK(select_vit_bucket(1025) == VitBucket::P2048, "1025 patches -> P2048");
    CHECK(select_vit_bucket(2048) == VitBucket::P2048, "2048 patches -> P2048");
    CHECK(select_vit_bucket(2049) == VitBucket::P4096, "2049 patches -> P4096");
    CHECK(select_vit_bucket(4096) == VitBucket::P4096, "4096 patches -> P4096");

    CHECK(vit_bucket_merged_tokens(VitBucket::P256) == 64u, "P256 -> 64 merged tokens");
    CHECK(vit_bucket_merged_tokens(VitBucket::P1024) == 256u, "P1024 -> 256 merged tokens");
    CHECK(vit_bucket_merged_tokens(VitBucket::P2048) == 512u, "P2048 -> 512 merged tokens");
    CHECK(vit_bucket_merged_tokens(VitBucket::P4096) == 1024u, "P4096 -> 1024 merged tokens");
}

void test_image_patchification_and_posemb() {
    std::printf("[TEST] Image patchification, normalization, aspect cap, & 2D pos_embed...\n");

    // 1. Minimum 40x40 RGB image -> 2x2 grid = 4 patches = 1 merged token -> P256
    ImageInput img40;
    img40.width = 40;
    img40.height = 40;
    img40.channels = 3;
    img40.pixels.assign(40 * 40 * 3, 255u); // All white -> normalized +1.0
    for (size_t i = 0; i < 40 * 20; ++i) {
        // Top half black on channel 0 -> -1.0
        img40.pixels[i * 3 + 0] = 0u;
    }

    // Build synthetic 32x32x1024 linear ramp pos_embed table: pe[gy, gx, 0] = gy, pe[gy, gx, 1] = gx
    std::vector<float> pe_table(32 * 32 * kVitHiddenDim, 0.0f);
    for (uint32_t gy = 0; gy < 32; ++gy) {
        for (uint32_t gx = 0; gx < 32; ++gx) {
            float* cell = pe_table.data() + (size_t(gy) * 32u + gx) * kVitHiddenDim;
            cell[0] = static_cast<float>(gy);
            cell[1] = static_cast<float>(gx);
        }
    }

    auto p40 = patchify_image(img40, pe_table);
    CHECK(p40.has_value(), p40 ? "ok" : p40.error().message.c_str());
    if (p40) {
        CHECK(p40->grid_h == 2u && p40->grid_w == 2u, "40x40 -> 2x2 patch grid");
        CHECK(p40->valid_patches == 4u && p40->valid_merged_tokens == 1u, "4 patches -> 1 merged token");
        CHECK(p40->bucket == VitBucket::P256, "4 patches selects P256 bucket");
        CHECK(p40->patches_fp16.size() == 256u * kVitPatchDim, "patches padded to P256");
        CHECK(p40->attn_mask_fp16.size() == 257u, "attn_mask has CLS + 256");

        // Top-left patch (idx 0): channel 0 is 0 (-1.0), channel 1 is 255 (+1.0)
        CHECK(std::fabs(f16_to_f32(p40->patches_fp16[0]) + 1.0f) < 1e-3f, "Black pixel normalized to -1.0");
        CHECK(std::fabs(f16_to_f32(p40->patches_fp16[400]) - 1.0f) < 1e-3f, "White pixel normalized to +1.0");
        // Bottom-left patch (idx 2): channel 0 is 255 (+1.0)
        CHECK(std::fabs(f16_to_f32(p40->patches_fp16[2 * kVitPatchDim]) - 1.0f) < 1e-3f, "2x2 order bottom-left exact");

        // Attention mask: CLS(0) + patches 1..4 == 0.0, padded 5..256 == -65504.0
        CHECK(f16_to_f32(p40->attn_mask_fp16[0]) == 0.0f && f16_to_f32(p40->attn_mask_fp16[4]) == 0.0f,
              "CLS and valid patches unmasked");
        CHECK(f16_to_f32(p40->attn_mask_fp16[5]) < -60000.0f && f16_to_f32(p40->attn_mask_fp16[256]) < -60000.0f,
              "Padded patches masked with finite FP16 min");

        // Verify 2D pos_embed corner interpolation: (py=0,px=0)->(0,0), (py=1,px=1)->(31,31)
        CHECK(std::fabs(f16_to_f32(p40->pos_embed_fp16[0 * kVitHiddenDim + 0]) - 0.0f) < 1e-2f, "PE (0,0) y=0");
        CHECK(std::fabs(f16_to_f32(p40->pos_embed_fp16[3 * kVitHiddenDim + 0]) - 31.0f) < 1e-1f, "PE (1,1) y=31");
        CHECK(std::fabs(f16_to_f32(p40->pos_embed_fp16[3 * kVitHiddenDim + 1]) - 31.0f) < 1e-1f, "PE (1,1) x=31");
    }

    // 2. Bucket progression across sizes including RGBA & oversized 2560x2560 downscale cap
    auto p320 = patchify_image(make_synthetic_image(320, 320, 4)); // 16x16 = 256 -> P256
    CHECK(p320 && p320->bucket == VitBucket::P256 && p320->valid_merged_tokens == 64u, "320x320 RGBA -> P256");

    auto p640 = patchify_image(make_synthetic_image(640, 640, 3)); // 32x32 = 1024 -> P1024
    CHECK(p640 && p640->bucket == VitBucket::P1024 && p640->valid_merged_tokens == 256u, "640x640 -> P1024");

    auto p_rect = patchify_image(make_synthetic_image(1000, 800, 3)); // 50x40 = 2000 -> P2048
    CHECK(p_rect && p_rect->bucket == VitBucket::P2048 && p_rect->valid_merged_tokens == 500u, "1000x800 -> P2048");

    auto p_big = patchify_image(make_synthetic_image(2560, 2560, 3)); // > 4096 -> capped to 64x64 = 4096 -> P4096
    CHECK(p_big && p_big->bucket == VitBucket::P4096 && p_big->valid_patches == 4096u &&
          p_big->valid_merged_tokens == 1024u, "2560x2560 capped cleanly to 4096 patches (P4096)");

    // Invalid image rejected
    ImageInput bad{};
    auto bad_res = patchify_image(bad);
    CHECK(!bad_res && bad_res.error().code == ErrorCode::InvalidArgument, "Empty image rejected");
}

void test_iosurface_zero_copy_bridge() {
    std::printf("[TEST] ZeroCopyIOSurfaceBuffer (CVPixelBuffer/IOSurface + optional Metal bridge)...\n");

    auto dev_res = Metal4Device::create_default();
    Metal4Device* live_dev = dev_res ? &(*dev_res) : nullptr;

    // P256 output shape: [64 merged tokens, 2304 hidden] FP16 = 294,912 B = exact 18 x 16 KiB
    auto surf_res = ZeroCopyIOSurfaceBuffer::create_fp16(64, kVitOutDim, live_dev, "test_vit_p256_out");
    CHECK(surf_res.has_value(), surf_res ? "ok" : surf_res.error().message.c_str());
    if (!surf_res) return;

    CHECK(surf_res->rows() == 64u && surf_res->cols() == kVitOutDim, "IOSurface shape [64, 2304]");
    CHECK(surf_res->bytes_per_row() >= kVitOutDim * sizeof(uint16_t), "IOSurface bytes_per_row >= 4608");
    CHECK(surf_res->alloc_bytes() >= 64u * kVitOutDim * sizeof(uint16_t), "IOSurface alloc_bytes sufficient");
    std::printf("  IOSurface [64x2304 FP16]: iosurface=%d bpr=%zu alloc=%zu metal=%d zero_copy=%d\n",
                surf_res->is_iosurface_backed() ? 1 : 0,
                surf_res->bytes_per_row(), surf_res->alloc_bytes(),
                surf_res->has_metal_bridge() ? 1 : 0,
                surf_res->used_zero_copy_metal_bridge() ? 1 : 0);

    std::vector<uint16_t> pattern(64u * kVitOutDim);
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint16_t>((i * 37u + 11u) & 0x7BFFu);
    }
    CHECK(surf_res->write_fp16_rows(pattern).has_value(), "Write packed FP16 rows to IOSurface");
    auto readback = surf_res->read_fp16_rows(64u);
    CHECK(readback.has_value() && *readback == pattern, "IOSurface readback bit-exact");

    if (live_dev) {
        CHECK(surf_res->has_metal_bridge() && surf_res->gpu_address() != 0,
              "Live Metal 4 device bridged IOSurface to GPU VA");
    }
}

void test_ane_vit_runtime_async_and_arena2_fallback() {
    std::printf("[TEST] AneVit hardware query, async overlap, require_ane guard, & Arena-2 fallback...\n");

    const AneHardwareInfo hw = AneVit::query_ane_hardware();
    std::printf("  ANE hardware query: available=%d cores=%d\n",
                hw.ane_available ? 1 : 0, hw.ane_core_count);

    // 1. require_ane=true with missing model_dir cleanly returns NotFound
    AneVitConfig req_cfg{};
    req_cfg.model_dir = std::filesystem::temp_directory_path() / "octoling_nonexistent_vit_dir";
    req_cfg.require_ane = true;
    auto req_res = AneVit::create(req_cfg);
    CHECK(!req_res && req_res.error().code == ErrorCode::NotFound,
          "require_ane=true fails cleanly when .mlmodelc bundles absent");

    // 2. Async mock fallback overlapping simulated GPU text-prefix prefill
    AneVitConfig mock_cfg{};
    mock_cfg.require_ane = false;
    mock_cfg.allow_mock_fallback = true;
    mock_cfg.enable_iosurface_zero_copy = true;
    auto vit_mock = AneVit::create(mock_cfg);
    CHECK(vit_mock.has_value(), "AneVit created with mock fallback");
    if (vit_mock) {
        auto img1 = make_synthetic_image(120, 80, 3);  // 6x4 = 24 patches -> 6 merged tokens (P256)
        auto img2 = make_synthetic_image(640, 640, 3); // 32x32 = 1024 patches -> 256 merged tokens (P1024)

        auto fut1 = (*vit_mock)->encode_image_async(img1);
        auto fut2 = (*vit_mock)->encode_image_async(img2);

        // Simulate concurrent GPU text-prefix work while ViT runs asynchronously
        volatile uint64_t spin_work = 0;
        for (uint64_t i = 0; i < 10000; ++i) spin_work += i;
        (void)spin_work;

        auto r1 = fut1.get();
        auto r2 = fut2.get();
        CHECK(r1.has_value() && r1->bucket == VitBucket::P256 && r1->valid_merged_tokens == 6u,
              "Async ViT P256 output exact");
        CHECK(r2.has_value() && r2->bucket == VitBucket::P1024 && r2->valid_merged_tokens == 256u,
              "Async ViT P1024 output exact");
        if (r1) {
            CHECK(r1->backend == VitBackend::MockFallback, "Mock fallback backend reported");
            CHECK(r1->gpu_output_dtype == DType::BF16, "Default GPU output dtype is BF16 matching inkling_safe.metal");
            CHECK(r1->host_embeds_fp16.size() == 6u * kVitOutDim, "FP16 output size = 6 x 2304");
            CHECK(r1->host_embeds_bf16.size() == 6u * kVitOutDim, "BF16 output size = 6 x 2304");
            CHECK(r1->surface_output.valid(), "IOSurface/CVPixelBuffer output populated");
            if (!r1->surface_output.is_iosurface_backed()) {
                CHECK(!r1->used_zero_copy_iosurface, "Never falsely claims zero-copy IOSurface in sandbox");
            }
            bool all_finite = true;
            for (size_t i = 0; i < r1->host_embeds_fp16.size(); ++i) {
                const float f16 = f16_to_f32(r1->host_embeds_fp16[i]);
                const float bf16 = std::bit_cast<float>(static_cast<uint32_t>(r1->host_embeds_bf16[i]) << 16);
                if (!std::isfinite(f16) || !std::isfinite(bf16) || std::fabs(f16 - bf16) > 0.02f) {
                    all_finite = false;
                    break;
                }
            }
            CHECK(all_finite, "All FP16 and BF16 embeddings finite and numerically aligned");
        }

        // Regression test (#58 Fix 4): destroy AneVit while async encode is in flight (zero UAF!)
        auto fut_uaf = (*vit_mock)->encode_image_async(make_synthetic_image(320, 320, 3));
        vit_mock->reset();
        auto res_uaf = fut_uaf.get();
        CHECK(res_uaf.has_value() && res_uaf->valid_merged_tokens == 64u,
              "Destroying AneVit during in-flight encode_image_async completes safely (zero UAF)");
    }

    // 3. Real Arena-2 BF16/FP32 Vision Tower fallback math verification (1-layer synthetic exact shapes)
    std::printf("  Testing real Arena-2 BF16/FP32 ViT fallback (ln_pre + MHSA + LayerScale + 2x2 merge + proj)...\n");
    const uint16_t bf_one  = f32_to_bf16(1.0f);
    const uint16_t bf_zero = f32_to_bf16(0.0f);
    const uint16_t bf_sm   = f32_to_bf16(0.01f);
    const uint16_t bf_ls   = f32_to_bf16(0.1f);

    std::vector<uint16_t> cls_emb(kVitHiddenDim, bf_sm);
    std::vector<uint16_t> cls_pe(kVitHiddenDim, bf_zero);
    std::vector<uint16_t> patch_w(kVitHiddenDim * kVitPatchDim, bf_zero);
    for (uint32_t i = 0; i < kVitHiddenDim; ++i) {
        patch_w[size_t(i) * kVitPatchDim + (i % kVitPatchDim)] = f32_to_bf16(0.5f);
    }
    std::vector<uint16_t> pos_emb(32u * 32u * kVitHiddenDim, bf_zero);
    std::vector<uint16_t> ones_h(kVitHiddenDim, bf_one);
    std::vector<uint16_t> zeros_h(kVitHiddenDim, bf_zero);
    std::vector<uint16_t> ls_gamma(kVitHiddenDim, bf_ls);
    std::vector<uint16_t> eye_hh(kVitHiddenDim * kVitHiddenDim, bf_zero);
    for (uint32_t i = 0; i < kVitHiddenDim; ++i) eye_hh[size_t(i) * kVitHiddenDim + i] = f32_to_bf16(0.25f);
    std::vector<uint16_t> c_fc_w(kVitMlpDim * kVitHiddenDim, bf_zero);
    for (uint32_t i = 0; i < kVitHiddenDim; ++i) c_fc_w[size_t(i) * kVitHiddenDim + i] = f32_to_bf16(0.25f);
    std::vector<uint16_t> c_fc_b(kVitMlpDim, bf_zero);
    std::vector<uint16_t> c_proj_w(kVitHiddenDim * kVitMlpDim, bf_zero);
    for (uint32_t i = 0; i < kVitHiddenDim; ++i) c_proj_w[size_t(i) * kVitMlpDim + i] = f32_to_bf16(0.25f);

    std::vector<uint16_t> proj_in_w(kVitProjHiddenDim * kVitProjHiddenDim, bf_zero);
    for (uint32_t i = 0; i < kVitProjHiddenDim; ++i) {
        proj_in_w[size_t(i) * kVitProjHiddenDim + i] = f32_to_bf16(0.5f);
    }
    std::vector<uint16_t> proj_out_w(kVitOutDim * kVitProjHiddenDim, bf_zero);
    for (uint32_t i = 0; i < kVitOutDim; ++i) {
        proj_out_w[size_t(i) * kVitProjHiddenDim + i] = f32_to_bf16(1.0f);
    }

    Arena2VitLayerWeights layer0{};
    layer0.ln_1_weight = ones_h.data();   layer0.ln_1_bias = zeros_h.data();
    layer0.q_weight = eye_hh.data();      layer0.q_bias = zeros_h.data();
    layer0.k_weight = eye_hh.data();      layer0.k_bias = zeros_h.data();
    layer0.v_weight = eye_hh.data();      layer0.v_bias = zeros_h.data();
    layer0.out_weight = eye_hh.data();    layer0.out_bias = zeros_h.data();
    layer0.ls_1_gamma = ls_gamma.data();
    layer0.ln_2_weight = ones_h.data();   layer0.ln_2_bias = zeros_h.data();
    layer0.c_fc_weight = c_fc_w.data();   layer0.c_fc_bias = c_fc_b.data();
    layer0.c_proj_weight = c_proj_w.data(); layer0.c_proj_bias = zeros_h.data();
    layer0.ls_2_gamma = ls_gamma.data();

    Arena2WeightsView a2{};
    a2.class_embedding = cls_emb.data();
    a2.cls_position_embedding = cls_pe.data();
    a2.patch_embedding_weight = patch_w.data();
    a2.position_embedding = pos_emb.data();
    a2.ln_pre_weight = ones_h.data();
    a2.ln_pre_bias = zeros_h.data();
    a2.num_layers = 1u;
    a2.layers = &layer0;
    a2.proj_in_weight = proj_in_w.data();
    a2.proj_out_weight = proj_out_w.data();

    AneVitConfig a2_cfg{};
    a2_cfg.require_ane = false;
    a2_cfg.allow_mock_fallback = false;
    a2_cfg.enable_iosurface_zero_copy = true;

    auto vit_a2 = AneVit::create(a2_cfg, nullptr, &a2);
    CHECK(vit_a2.has_value(), vit_a2 ? "ok" : vit_a2.error().message.c_str());
    if (vit_a2) {
        CHECK((*vit_a2)->has_position_embedding_table(), "Loaded 32x32 pos_embed from Arena-2 view");
        auto out = (*vit_a2)->encode_image_sync(make_synthetic_image(40, 40, 3));
        CHECK(out.has_value(), out ? "ok" : out.error().message.c_str());
        if (out) {
            CHECK(out->backend == VitBackend::Arena2CpuFallback, "Executed real Arena-2 CPU ViT fallback");
            CHECK(out->valid_merged_tokens == 1u && out->host_embeds_fp16.size() == kVitOutDim,
                  "40x40 -> 1 x 2304 projected visual token");
            bool any_nonzero = false;
            bool all_finite = true;
            for (uint16_t h : out->host_embeds_fp16) {
                const float v = f16_to_f32(h);
                if (!std::isfinite(v)) all_finite = false;
                if (std::fabs(v) > 1e-5f) any_nonzero = true;
            }
            CHECK(all_finite && any_nonzero, "Arena-2 ViT output finite and non-trivial");
            std::printf("  Arena-2 1-layer ViT latency: %.2f ms (out[0]=%.4f)\n",
                        out->latency_ms, f16_to_f32(out->host_embeds_fp16[0]));
        }
    }
}

} // namespace

int main() {
    test_vit_constants_and_bucket_selection();
    test_image_patchification_and_posemb();
    test_iosurface_zero_copy_bridge();
    test_ane_vit_runtime_async_and_arena2_fallback();

    if (g_failures == 0) {
        std::printf("ALL ANE VIT TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "ANE VIT TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
