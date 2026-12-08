# `.ink5` Binary Weight Container & `LayerDescriptor[48]` GPU VA Specification

**Target Model**: `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`, commit `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)  
**Target Silicon**: 128 GB Apple M5 Max (`16 KiB` VM pages, `128 B` SLC cachelines, 40-core Metal 4 GPU, `614 GB/s` LPDDR5X, `14.5 GB/s` NVMe SSD)  
**Reconciled Against**: [model_ground_truth.md](model_ground_truth.md) (all 12 ground-truth checkpoint findings), [env_capabilities.md](env_capabilities.md) (macOS 27.2 / Metal 4.1 `MTL4ArgumentTable` + `tensor_blockwise` MXFP8 `[1,32]`), [types.hpp](../include/octoling/types.hpp) (`octoling::GPUAddress`, `octoling::ModelConfig`), and [inkling2_m5max_inference_plan.md](../inkling2_m5max_inference_plan.md)

---

## 1. Container Architecture & File Header (`Page 0` + `Manifest`)

### 1.1 Alignment & Zero-Copy Residency Contract

1. **Page-Aligned Arenas (`16,384 B` = `16 KiB`)**: Every file section (`Header`, `Manifest`, `Arena 0..3`) and every Prelude/Core/Coda sub-region (`0A..0G`, `1A..1D`) begins on an exact `16,384`-byte offset and is zero-padded to a `16,384`-byte length. The runtime maps the file read-only with `mmap(PROT_READ, MAP_PRIVATE)` and wraps each Arena directly via Metal `newBuffer(bytesNoCopy:length:options:MTLResourceStorageModeShared)` into one permanent `MTLResidencySet` (with `mlock()` on Arena 0 and optional `madvise(MADV_WILLNEED)` on Prelude prefixes for `< 0.65 s` lazy boot).
2. **Cacheline-Aligned Tensors & Packets (`128 B`)**: Every tensor and quantized tile packet inside every Arena begins on an exact `128`-byte boundary (Apple M5 Max 48 MB SLC cacheline size), satisfying all Metal 4 SIMD/tensor alignment requirements.
3. **Endianness & ABI**: Little-endian ARM64. All binary header, manifest, and GPU descriptor structs are C++23 / Metal Shading Language (MSL) standard-layout PODs verified with `clang++ -std=c++23 -Wall -Wextra -Wpadded -Werror` (**zero implicit compiler padding**).

### 1.2 Top-Level File Layout

```text
Offset 0x0000_0000  [   16 KiB]  Page 0: Ink5FileHeader (4,096 B) + zero pad (12,288 B)
Offset 0x0000_4000  [  192 KiB]  Manifest: Ink5TensorRecord[1,536] (128 B each, 12 pages)
Offset 0x0003_4000  [  Arena 0]  Control Plane, Embeddings, Dense Attn, LM Head, DSpark (mlock'd)
Offset (16K-align)  [  Arena 1]  MoE Experts: L0–L19 NVFP4 + L20–L23 MXFP8 / INT8-g64
Offset (16K-align)  [  Arena 2]  23-Layer Vision Tower + Multimodal Projector (BF16)
Offset (16K-align)  [  Arena 3]  OPTIONAL: L0–L19 Calibrated Row-Wide INT8 Prefill Mirror
```

### 1.3 Verified File Sizes & Lazy Prelude-First Boot Time

| Section | `exact` Profile (Bytes / GB) | `turbo-safe` Profile (Bytes / GB) | Residency & Boot Policy |
| :--- | ---: | ---: | :--- |
| `Header` (Page 0) | `16,384 B` (`16 KiB`) | `16,384 B` (`16 KiB`) | Read once at startup, CRC-64 validated |
| `Manifest` (`1,536` slots) | `196,608 B` (`192 KiB`) | `196,608 B` (`192 KiB`) | `1,290` / `1,293` records (+40 w/ Arena 3) |
| **Arena 0** (`0A..0G`) | **`3,855,073,280 B` (`3.8551 GB`)** | **`2,458,484,736 B` (`2.4585 GB`)** | `mlock` + permanent `MTLResidencySet` |
| **Arena 1** (`1A..1D`) | **`15,670,444,032 B` (`15.6704 GB`)** | **`15,670,444,032 B` (`15.6704 GB`)** | Permanent `MTLResidencySet` |
| **Arena 2** (ViT + Proj) | **`636,518,400 B` (`0.6365 GB`)** | **`636,518,400 B` (`0.6365 GB`)** | Permanent `MTLResidencySet` / ANE source |
| **Total File (`Arenas 0..2`)** | **`20,162,248,704 B` (`20.1622 GB`)** | **`18,765,660,160 B` (`18.7657 GB`)** | `18.7776 GiB` / `17.4769 GiB` |
| **Optional Arena 3** (`L0–L19` INT8) | `20,431,503,360 B` (`20.4315 GB`) | `20,431,503,360 B` (`20.4315 GB`) | Opt-in `--prefill-int8-mirror` (`M >= 64`) |
| **Total File (`Arenas 0..3`)** | **`40,593,752,064 B` (`40.5938 GB`)** | **`39,197,163,520 B` (`39.1972 GB`)** | `37.8059 GiB` / `36.5052 GiB` |
| **Lazy Prelude Boot (`0A+0B+0C+1A`)** | **`4.6946 GB`** (`324 ms` @ `14.5 GB/s`) | **`4.5438 GB`** (`313 ms` @ `14.5 GB/s`) | Beats `< 0.65 s` lazy TTFT gate; Core/Coda stream in background |

### 1.4 C++23 / Binary ABI Definitions (`Ink5FileHeader`, `Ink5ModelConfig`, `Ink5TensorRecord`)

```cpp
#pragma once
#include <cstdint>

namespace ink5 {

enum Ink5ProfileFlags : uint64_t {
    INK5_FLAG_PROFILE_EXACT           = 1ULL << 0, // Mutually exclusive with TURBO_SAFE
    INK5_FLAG_PROFILE_TURBO_SAFE      = 1ULL << 1, // INT8-g64 Attn/Coda/LMHead + locked control plane
    INK5_FLAG_HAS_ARENA3_INT8_MIRROR  = 1ULL << 2, // Arena 3 calibrated row-wide INT8 prefill mirror
    INK5_FLAG_HAS_DSPARK_MTP          = 1ULL << 3, // Sub-region 0G (mtp.safetensors) present
    INK5_FLAG_DSPARK_W4_BODY          = 1ULL << 4, // DSpark 3-layer dense GEMMs in W4-g64
    INK5_FLAG_DSPARK_TOP32K_HEAD      = 1ULL << 5, // Derived Top-32k W4 draft head + LUT + bitmap
    INK5_FLAG_HAS_VISION              = 1ULL << 6, // Arena 2 23-layer ViT present
    INK5_FLAG_LM_HEAD_PADDED_201088   = 1ULL << 7, // unembed padded 201,024 -> 201,088 (128 * 1571)
    INK5_FLAG_PRELUDE_FIRST_LAYOUT    = 1ULL << 8, // 0A+0B+0C and 1A ordered Prelude L0..L5 first
};

enum Ink5DTypeFormat : uint32_t {
    INK5_FMT_F32                = 0,
    INK5_FMT_BF16               = 1,
    INK5_FMT_FP16               = 2,
    INK5_FMT_NVFP4_PKT_32x64    = 3, // 1,152 B = 9 CL: 1,024 B FP4 (U8) + 128 B E4M3 [1,16] scales
    INK5_FMT_MXFP8_PKT_64x64    = 4, // 4,224 B = 33 CL: 4,096 B FP8 (E4M3) + 128 B UE8M0 [1,32] scales
    INK5_FMT_INT8_G64_PKT_64x64 = 5, // 4,224 B = 33 CL: 4,096 B INT8 + 128 B FP16 [1,64] scales
    INK5_FMT_INT8_ROW_WIDE      = 6, // Arena 3: [N, K] int8 + [N] f32 per-row scales
    INK5_FMT_W4_G64_PKT_64x64   = 7, // 2,176 B = 17 CL: 2,048 B INT4/FP4 + 128 B FP16 [1,64] scales
    INK5_FMT_U32                = 8, // Remap LUT / xgrammar bitmap
};

// Exact 256-byte model hyperparameters (reconciled with config.json & hf_quant_config.json)
struct alignas(8) Ink5ModelConfig {
    // Text LLM geometry (64 B)
    uint32_t hidden_size;                // 2304
    uint32_t num_physical_layers;        // 24
    uint32_t num_logical_visits;         // 48
    uint32_t core_start;                 // 6
    uint32_t core_end;                   // 18 (exclusive)
    uint32_t num_passes;                 // 3
    uint32_t gate_rank;                  // 64
    uint32_t vocab_size;                 // 201024 (checkpoint rows)
    uint32_t unpadded_vocab_size;        // 200058 (valid IDs 0..200057; mask >= 200058 to -inf!)
    uint32_t padded_lm_head_vocab;       // 201088 (128 * 1571)
    uint32_t num_attention_heads;        // 24
    uint32_t num_kv_heads;               // 8
    uint32_t head_dim;                   // 128
    uint32_t d_rel;                      // 16
    uint32_t rel_extent;                 // 1024
    uint32_t sliding_window_size;        // 1024

    // SConv / AttnRes / MoE / Special Token IDs (64 B)
    uint32_t sconv_kernel_size;          // 4
    uint32_t n_layers_per_attn_res_blk;  // 6
    uint32_t n_routed_experts;           // 128
    uint32_t num_experts_per_tok;        // 8
    uint32_t intermediate_size;          // 1152
    uint32_t nvfp4_layer_end;            // 20 (L0..L19 NVFP4, L20..L23 MXFP8/INT8-g64)
    uint32_t local_layer_mask;           // 0x007DF7DF (20 local SWA layers)
    uint32_t global_layer_mask;          // 0x00820820 (L5, L11, L17, L23)
    uint32_t model_max_length;           // 1048576
    uint32_t log_scaling_n_floor;        // 8192
    uint32_t eos_token_id;               // 200006 (<|content_model_end_sampling|>)
    uint32_t pad_token_id;               // 199999 (<|endoftext|>)
    uint32_t image_token_id;             // 200054 (<|unused_200054|>)
    uint32_t special_token_start;        // 199998
    uint32_t special_token_count;        // 60 (199998..200057)
    uint32_t model_flags;                // b0:value_norm_no_gamma, b1:attn_res_norm_values, b2:use_gate_bias, b3:is_varloop

    // Float hyperparameters (48 B)
    float    rms_norm_eps;               // 1e-6f
    float    qk_l2_clip_threshold;       // 22.627416997969522f (16*sqrt(2))
    float    rel_l2_clip_threshold;      // 8.0f
    float    log_scaling_alpha;          // 0.1f
    float    final_logit_softcapping;    // 30.0f
    float    mlp_gate_softcap;           // 4.0f
    float    mlp_up_softcap;             // 25.0f
    float    route_scale;                // 8.0f
    float    nvfp4_outer_scale_denom;    // 2688.0f (448.0 * 6.0)
    float    mtp_rope_theta;             // 1000000.0f
    float    vision_layer_norm_eps;      // 1e-5f
    float    _reserved_f32;              // 0.0f

    // MTP / DSpark config (48 B)
    uint32_t mtp_num_layers;             // 3
    uint32_t mtp_intermediate_size;      // 9216
    uint32_t mtp_block_size;             // 8
    uint32_t mtp_markov_rank;            // 256
    uint32_t mtp_local_layer_mask;       // 0x5 (layers 0, 2 SWA; layer 1 Global)
    uint32_t mtp_sliding_window_size;    // 1024
    uint32_t mtp_target_layer_ids[4];    // {5, 23, 41, 48}
    uint32_t mtp_tap_index_mode;         // 0 = 0-based visits {5,23,41} + post-norm(48); 1 = 1-based hidden_states
    uint32_t mtp_top_k_head_vocab;       // 32768 (0 in exact profile)

    // Vision Tower config (32 B)
    uint32_t vision_num_layers;          // 23
    uint32_t vision_hidden_size;         // 1024
    uint32_t vision_num_heads;           // 16
    uint32_t vision_native_patch_size;   // 20
    uint32_t vision_adapter_merge_size;  // 2
    uint32_t vision_proj_hidden_dim;     // 4096
    uint32_t vision_posemb_grid_size;    // 32
    uint32_t vision_temporal_patch_size; // 2 (metadata; patch_embedding input is 3*20*20=1200)
};
static_assert(sizeof(Ink5ModelConfig) == 256);

struct alignas(8) Ink5ArenaEntry {
    uint32_t arena_id;             // 0..3
    uint32_t flags;                // b0:PRESENT, b1:MLOCK, b2:RESIDENCY_SET, b3:PRELUDE_FIRST
    uint64_t file_offset;          // Multiple of 16,384
    uint64_t byte_length;          // Multiple of 16,384
    uint64_t payload_bytes;        // Unpadded valid bytes
    uint64_t prelude_prefix_bytes; // Multiple of 16,384 needed before Prelude can execute
    uint64_t crc64;                // CRC-64/XZ (0 if skipped during fast offline pack)
    uint32_t record_start_idx;     // First Ink5TensorRecord index in Manifest
    uint32_t record_count;         // Count of records belonging to this Arena
    uint64_t reserved;             // 0
};
static_assert(sizeof(Ink5ArenaEntry) == 64);

struct alignas(8) Ink5SubRegionEntry {
    uint32_t arena_id;             // 0..3
    uint32_t subregion_id;         // 0x0A..0x0G, 0x1A..0x1D, 0x2A, 0x3A..0x3C
    uint64_t arena_offset;         // Multiple of 16,384
    uint64_t byte_length;          // Multiple of 16,384
    uint64_t flags;                // b0:PRELUDE_BOOT_CRITICAL, b1:LOCKED_CONTROL_PLANE
};
static_assert(sizeof(Ink5SubRegionEntry) == 32);

struct alignas(8) Ink5FileHeader {
    char               magic[4];                    // {'I','N','K','5'}
    uint32_t           format_version;              // 1
    uint32_t           header_bytes;                // 4096 (Page 0 padded to 16,384)
    uint32_t           page_size;                   // 16384
    uint64_t           profile_flags;               // Ink5ProfileFlags
    uint64_t           total_file_bytes;            // Exact file size (multiple of 16,384)
    uint64_t           manifest_file_offset;        // 16384 (0x4000)
    uint64_t           manifest_byte_length;        // 196608 (192 KiB = 1,536 records)
    uint32_t           manifest_record_count;       // 1290..1333
    uint32_t           manifest_record_stride;      // 128
    uint64_t           header_crc64;                // CRC-64/XZ over [0..4095] with this field=0
    uint64_t           manifest_crc64;              // CRC-64/XZ over Manifest section
    uint8_t            checkpoint_commit_ascii[40]; // "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    uint8_t            config_sha256[32];           // SHA-256(config.json || hf_quant_config.json)
    uint32_t           num_arenas;                  // 3 (base) or 4 (with Arena 3)
    uint32_t           num_subregions;              // 12..15
    Ink5ModelConfig    config;                      // 256 B
    Ink5ArenaEntry     arenas[8];                   // 512 B
    Ink5SubRegionEntry subregions[16];              // 512 B
    uint8_t            reserved[2664];              // Zero-filled to exact 4,096 B
};
static_assert(sizeof(Ink5FileHeader) == 4096);

struct alignas(8) Ink5TensorRecord {
    char     name[80];         // NUL-terminated verbatim HF key (max checkpoint len = 66)
    uint32_t arena_id;         // 0..3
    uint32_t dtype_format;     // Ink5DTypeFormat
    uint64_t arena_offset;     // Multiple of 128 B
    uint64_t byte_size;        // Exact packed byte size
    uint32_t shape[4];         // Logical dims (unused = 0)
    uint32_t quant_group_size; // 0=dense, 16=NVFP4, 32=MXFP8, 64=INT8-g64/W4-g64, 0xFFFF=row-wide
    uint32_t flags;            // b0:LOCKED_CONTROL, b1:INTERLEAVED_GATE_UP, b2:PADDED_ROWS, b3:DERIVED
};
static_assert(sizeof(Ink5TensorRecord) == 128);

} // namespace ink5
```

---

## 2. Exact Placement of All `1,244 + 54 = 1,298` Tensors Across Arenas 0–3

### 2.1 Arena 0 — `mlock`ed Control Plane, Embeddings, Attention, LM Head & `DSpark` (`0A..0G`)

Ordered **Prelude-first** (`0A + 0B + 0C` forms a single contiguous boot prefix at offset `0` of Arena 0). Every sub-region is `16 KiB`-aligned; every tensor inside is `128 B`-aligned.

| Sub-Region | Contents (Exact Source Tensors) | `exact` Offset / Size | `turbo-safe` Offset / Size |
| :--- | :--- | ---: | ---: |
| **`0A` ProtectedFP32 Spine** *(194 records, locked `F32`)* | `attn_res.attn_queries.{0..22}` (`19×[2304]` + `4×[3,2304]` at `4,10,16,22`), `attn_res.mlp_queries.{0..23}` (`[2304]`), `attn_res.output_query` (`[2304]`), `middle_cycle_cross_pass_queries` (`[24,2304]`), `middle_cycle_cross_pass_kv_queries` (`[24,2304]`), `layers.{0..23}.mlp.gate.bias` (`[128]`), **plus** `L0–L19` NVFP4 per-expert precomputed `w13/w2_outer_scale [128]` (`= amax / 2688.0`) + raw `w13/w2_weight_amax [128]` + raw `outer_scale_denominator [1]` (`2688.0`). | `0x0000_0000` / **`1,032,192 B`** (`1.032 MB`) | `0x0000_0000` / **`1,032,192 B`** (`1.032 MB`) |
| **`0B` Embeddings & Global Norms** *(3 records, locked `BF16`)* | `model.llm.embed.weight` (`[201024,2304]`, rows `200058..201023` preserved), `model.llm.embed_norm.weight` (`[2304]`), `model.llm.norm.weight` (`[2304]`). | `0x000F_C000` / **`926,334,976 B`** (`926.335 MB`) | `0x000F_C000` / **`926,334,976 B`** (`926.335 MB`) |
| **`0C` Prelude `L0–L5` Dense & Control** *(112 records)* | For each `l ∈ [0..5]`: locked `BF16` control (`attn_norm` on `0..4` OR `q/k/v_input_norm` on `5`; `mlp_norm`; `attn_sconv [2304,1,4]`; `mlp_sconv [2304,1,4]`; static `k/v_sconv.weight [1024,1,4]` on `0..4` OR dynamic `k/v_sconv.{static_w [4,1024], weight_proj [32,2304]}` on `5`; `wr_du [384,2304]`; `rel_l2_clip.scale [24,16]`; `rel_logits_proj.proj [16,1024]`; `q_l2_clip.scale [24,128]`; `attn_sink_proj [24,2304]`; `mlp.gate.weight [128,2304]`) + Attention `Q/G/K/V/O` (`wq_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud`) as 5 separate `128 B`-aligned buffers (`BF16` in `exact`, `INT8-g64` in `turbo-safe`). | `0x3746_8000` / **`327,172,096 B`** (`327.172 MB`) | `0x3746_8000` / **`176,324,608 B`** (`176.325 MB`) |
| **`0D` Core `L6–L17` Dense & Control** *(368 records)* | Same per-layer layout as `0C` for `l ∈ [6..17]` (Global `L11, L17` use `q/k/v_input_norm` + dynamic `k/v_sconv`), **plus** locked `BF16` `controllers.{attn,k,v,mlp}.{down_weight [64,4608], forget_weight [2304,64], gain_weight [2304,64]}` (`144` tensors = `56.623 MB`, shared across Passes 2 & 3). | `0x4AC6_C000` / **`710,950,912 B`** (`710.951 MB`) | `0x41C9_0000` / **`409,255,936 B`** (`409.256 MB`) |
| **`0E` Coda `L18–L23` Dense & Control** *(112 records)* | Same per-layer layout as `0C` for `l ∈ [18..23]` (Global `L23` uses `q/k/v_input_norm` + dynamic `k/v_sconv`). | `0x7527_0000` / **`327,172,096 B`** (`327.172 MB`) | `0x5A2D_C000` / **`176,324,608 B`** (`176.325 MB`) |
| **`0F` 201k LM Head (`201,088`-Padded)** *(1 record)* | `model.llm.unembed.weight` padded from `[201024, 2304]` to `[201088, 2304]` (`64` zero tail rows so `201,088 = 128 × 1,571`). `BF16` in `exact`; `INT8-g64` (`3,142 × 36` packets of `4,224 B`) in `turbo-safe`. **Epilogue hard-masks all `vocab_id >= 200,058` (`unpadded_vocab_size`) to `-inf`!** | `0x88A7_4000` / **`926,613,504 B`** (`926.614 MB`) | `0x64B0_4000` / **`477,790,208 B`** (`477.790 MB`) |
| **`0G` `DSpark` / MTP (`mtp.safetensors`)** *(54 / 57 records)* | All `54` tensors from `mtp.safetensors`: `fuse_weight [4,4]`, `mask_embed [2304]`, `norm.weight [2304]`, `layers.{0..2}` (DFlare `dflare_norm`, `input/post_attention_layernorm`, `q/k/k_ctx` norms, `q/k/v/k_ctx/v_ctx/o_proj`, dense SwiGLU `gate/up/down_proj`), and `markov_head` (`dflare_norm`, `markov_w1 [201024,256]`, `rnn_proj.{weight,bias}`, `hidden_out.{weight,bias}`). In `turbo-safe`: 27 body GEMMs in `W4-g64` (`139.12 MB`), all norms + `fuse_weight` + `mask_embed` + entire `markov_head` locked `BF16` (`111.99 MB`), plus derived Top-32k `W4-g64` head (`40.11 MB`), `U32[32768]` remap LUT (`128 KiB`), and `200,058`-bit `xgrammar` bitmap (`25,088 B`). | `0xBFE2_4000` / **`635,797,504 B`** (`635.798 MB`) | `0x812A_C000` / **`291,422,208 B`** (`291.422 MB`) |
| **Total Arena 0** | **`780` records (`exact`) / `783` records (`turbo-safe`)** | **`3,855,073,280 B`** (`3.8551 GB`) | **`2,458,484,736 B`** (`2.4585 GB`) |

> **Why Attention `Q/G/K/V/O` are stored as 5 independent `128 B`-aligned buffers**: Because **28 of 48 visits** (all 8 Global visits across every pass + all 20 Local visits in Passes 2 & 3) project `Q/G` from `x_Q`, `K` from `x_K`, and `V` from `x_V`, storing `wq_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud` as separate buffers avoids duplicating weights across 1-input vs. 3-input passes while still allowing Family A's 128-TG balanced dispatch to read `Q/G/K/V` cleanly via `LayerDescriptor` VAs.

### 2.2 Arena 1 — MoE Experts (`1A..1D`, Exact `15,670,444,032 B` in Both Profiles)

Arena 1 has **zero padding overhead** — every physical layer is an exact integer multiple of `16 KiB` (`34,992 × 16 KiB` for NVFP4 layers; `64,152 × 16 KiB` for MXFP8/`INT8-g64` layers), and both `exact` and `turbo-safe` have **identical Arena 1 byte offsets and strides**!

#### Sub-Region Map (Prelude-First Order)

| Sub-Region | Physical Layers | Format (`exact` / `turbo-safe`) | Arena 1 Offset | Exact Byte Size | Layer Stride (`16 KiB` Pages) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`1A` Prelude Experts** | `L0–L5` (6) | `NVFP4 32×64` / `NVFP4 32×64` | `0x0000_0000` | **`3,439,853,568 B`** (`3.4399 GB`) | `573,308,928 B` (`34,992` pg) |
| **`1B` Core Experts** | `L6–L17` (12) | `NVFP4 32×64` / `NVFP4 32×64` | `0x00CD_080000` | **`6,879,707,136 B`** (`6.8797 GB`) | `573,308,928 B` (`34,992` pg) |
| **`1C` Coda NVFP4** | `L18–L19` (2) | `NVFP4 32×64` / `NVFP4 32×64` | `0x0267_180000` | **`1,146,617,856 B`** (`1.1466 GB`) | `573,308,928 B` (`34,992` pg) |
| **`1D` Coda 8-Bit** | `L20–L23` (4) | `MXFP8 64×64` / `INT8-g64 64×64` | `0x02AB_700000` | **`4,204,265,472 B`** (`4.2043 GB`) | `1,051,066,368 B` (`64,152` pg) |
| **Total Arena 1** | **24 layers (`48` records)** | — | — | **`15,670,444,032 B`** (`15.6704 GB`) | `956,448` pages |

#### Exact Binary Packet Layouts Inside Arena 1

1. **`INK5_FMT_NVFP4_PKT_32x64` (`L0–L19`, untouched in both `exact` and `turbo-safe`)**:
   - **Packet Geometry (`1,152 B = 9 × 128 B` cachelines)** covering `N_tile = 32` rows × `K_tile = 64` columns:
     - Bytes `0..1023` (`8 CL`): `32 × 32 B` row-major packed `uint8_t` FP4 E2M1 nibbles (low nibble `b & 0xF` = even `k`, high nibble `b >> 4` = odd `k`).
     - Bytes `1024..1151` (`1 CL`): `32 × 4 B` row-major `float8_e4m3fn` inner scales (1 scale per `16` K elements).
   - **Outer Scale**: Loaded once per expert from Arena 0A (`va_experts_w{13,2}_outer_scale[e]`, FP32 `= weight_amax[e] / 2688.0`).
   - **`w13` Interleaved `[Gate, Up]` Ordering** (`logical [128, 2304, 2304]`, `N_gate = 1152 = 36 × 32`, `K = 2304 = 36 × 64`; **raw HF checkpoint rows are even/odd interleaved `w13[0::2]` = Gate, `w13[1::2]` = Up**):
     - For each expert `e ∈ [0..127]`, for each `n_blk ∈ [0..35]`, for each `k_blk ∈ [0..35]`: store `[Gate_pkt(e, n_blk, k_blk), Up_pkt(e, n_blk, k_blk)]` back-to-back (`2,304 B = 18 CL` per K-step).
     - Enables single-pass streaming into SwiGLU with official softcap formula `softcap(gate, 4.0) * sigmoid(RAW gate) * softcap(up, 25.0)` directly in registers.
     - Per-expert `w13` stride = `36 × 36 × 2 × 1,152 B = 2,985,984 B` (`23,328 CL`). All 128 experts = `382,205,952 B` (`23,328` pages).
   - **`w2` Down Ordering** (`logical [128, 2304, 1152]`, `N = 2304 = 72 × 32`, `K = 1152 = 18 × 64`):
     - For each expert `e ∈ [0..127]`, `n_blk ∈ [0..71]`, `k_blk ∈ [0..17]`: `Down_pkt(e, n_blk, k_blk)` (`1,152 B`).
     - Per-expert `w2` stride = `72 × 18 × 1,152 B = 1,492,992 B` (`11,664 CL`). All 128 experts = `191,102,976 B` (`11,664` pages).
   - Within each layer, `w13[128]` is stored contiguously followed immediately by `w2[128]` (`382,205,952 + 191,102,976 = 573,308,928 B`).

2. **`INK5_FMT_MXFP8_PKT_64x64` (`L20–L23` in `exact`) & `INK5_FMT_INT8_G64_PKT_64x64` (`L20–L23` in `turbo-safe`)**:
   - **Packet Geometry (`4,224 B = 33 × 128 B` cachelines)** covering `N_tile = 64` rows × `K_tile = 64` columns:
     - **MXFP8 (`exact`)**: Bytes `0..4095` (`32 CL`) = `64 × 64` `float8_e4m3fn` weights; Bytes `4096..4223` (`1 CL`) = `64 × 2 B` per-row **`[1, 32]`** `uint8_t` `UE8M0` scales (`2^(byte - 127)`, reflecting verified checkpoint ground truth rather than stale `[32, 32]` config metadata).
     - **`INT8-g64` (`turbo-safe`)**: Bytes `0..4095` (`32 CL`) = `64 × 64` symmetric `int8_t` weights (`clamp(round(w / s), -127, 127)`); Bytes `4096..4223` (`1 CL`) = `64 × 2 B` `half` (`FP16`) per-row-per-64-element scales (`s = max(|w_blk|) / 127.0`).
   - **`w13` Interleaved `[Gate, Up]` Ordering** (`N_gate = 1152 = 18 × 64`, `K = 2304 = 36 × 64`):
     - `[Gate_pkt(e, n_blk, k_blk), Up_pkt(e, n_blk, k_blk)]` (`8,448 B = 66 CL` per K-step).
     - Per-expert `w13` stride = `18 × 36 × 2 × 4,224 B = 5,474,304 B` (`42,768 CL`). All 128 experts = `700,710,912 B`.
   - **`w2` Down Ordering** (`N = 2304 = 36 × 64`, `K = 1152 = 18 × 64`):
     - Per-expert `w2` stride = `36 × 18 × 4,224 B = 2,737,152 B` (`21,384 CL`). All 128 experts = `350,355,456 B`.
   - Layer total = `1,051,066,368 B` (`64,152` pages) in **both** profiles!

### 2.3 Arena 2 — 23-Layer Vision Tower + Projector (`model.visual.*`)

- All **`422` tensors** in native `BF16`, `128 B`-aligned inside `16 KiB`-padded Arena 2: **`636,518,400 B` (`0.6365 GB` / `0.5928 GiB`)** (raw payload `636,512,256 B`).
- Sequential layout:
  1. `backbone.embeddings`: `class_embedding [1024]`, `cls_position_embedding [1024]`, `patch_embedding.weight [1024, 1200]` (`3×20×20`), `position_embedding [1024, 1024]` (`32×32` grid), `ln_pre.{weight,bias} [1024]`.
  2. `backbone.layers.0..22`: per layer contiguous (`ln_1.{w,b}`, `self_attn.{q,k,v,out}_proj.{w,b}`, `ls_1.gamma [1024]`, `ln_2.{w,b}`, `mlp.{c_fc,c_proj}.{w,b}`, `ls_2.gamma [1024]`).
  3. Projector (`adapter_merge_size = 2`, bias-free): `proj_in.weight [4096, 4096]`, `proj_out.weight [2304, 4096]`.

### 2.4 Optional Arena 3 — Calibrated Row-Wide `INT8` Prefill Mirror (`L0–L19`, Opt-In)

Present iff `INK5_FLAG_HAS_ARENA3_INT8_MIRROR` is set. Strictly read during compute-bound prefill (`M >= 64`) on M5 Max `INT8×INT8` `matmul2d` Neural Accelerators (never used for `B = 1..5` decode). Ordered Prelude-first (`L0–L5`, `L6–L17`, `L18–L19`):

- **Per-Expert `w13` Mirror (`5,317,632 B = 41,544 CL`)**:
  - `w13_int8`: `[2304, 2304]` `int8_t` (`5,308,416 B` = `41,472 CL`, rows `0..1151` Gate + rows `1152..2303` Up, stored row-major or `64×64` NA-tiled with `K` contiguous).
  - `w13_row_scale`: `[2304]` `float32` (`9,216 B` = `72 CL`, **1 FP32 scale per full `K = 2304` row**, zero mid-K rescaling!).
- **Per-Expert `w2` Mirror (`2,663,424 B = 20,808 CL`)**:
  - `w2_int8`: `[2304, 1152]` `int8_t` (`2,654,208 B` = `20,736 CL`).
  - `w2_row_scale`: `[2304]` `float32` (`9,216 B` = `72 CL`, **1 FP32 scale per full `K = 1152` row**).
- **Per-Layer Total (128 experts)**: `128 × (5,317,632 + 2,663,424) = 1,021,575,168 B` (`62,352 × 16 KiB` — exact page multiple).
- **Total Arena 3 (`20` layers `L0–L19`, `40` records)**: **`20,431,503,360 B` (`20.4315 GB` / `19.0283 GiB`)**.
- **Offline Calibration Rule**: Dequantize `L0–L19` NVFP4 weights via exact `fp4 * e4m3 * (amax / 2688.0)`, compute per-row symmetric scale `s[r] = clip_alpha * max(|w[r, :]|) / 127.0` (`clip_alpha ∈ (0, 1]` MSE-calibrated, gated by Tier 3 MRCR `>= 98%`), store `q[r, k] = clamp(round(w[r, k] / s[r]), -127, 127)`.

---

## 3. Exact `turbo-safe` Quantization Policy vs. Locked Control Plane

### 3.1 Strictly Locked `FP32` / `BF16` Tensors (NEVER Quantized in Either Profile)

Every tensor below stays bit-identical to the checkpoint (`FP32` or `BF16`) in **both** `exact` and `turbo-safe`:

| Category | Exact Tensors | Dtype | Total Stored Bytes | Why Locked |
| :--- | :--- | :--- | ---: | :--- |
| **AttnRes & Cross-Pass Queries** | `attn_res.{attn_queries.0..22, mlp_queries.0..23, output_query}`, `middle_cycle_cross_pass_{,kv_}queries` | `F32` | `958,464 B` | Residual routing spine; runs in `inkling_safe.metallib` (`FP_CONTRACT OFF`) |
| **MoE Router Bias & NVFP4 Outer Scales** | `layers.{0..23}.mlp.gate.bias`, `L0–L19` `w13/w2` `outer_scale`, `amax`, `outer_scale_denominator` | `F32` | `53,408 B` | Top-8 tie-break & NVFP4 outer scale stability |
| **Embeddings & All Layer Norms** | `embed.weight`, `embed_norm`, `norm`, `attn_norm` (20), `q/k/v_input_norm` (4×3), `mlp_norm` (24) | `BF16` | `926,581,248 B` | Embedding lookup = 1 row/tok (`4.6 KB`); norms are tiny & scale-critical |
| **Pass-Gate Controllers (`L6–L17`)** | `controllers.{attn,k,v,mlp}.{down_weight, forget_weight, gain_weight}` (`144` tensors) | `BF16` | `56,623,104 B` | Cross-pass `1 - tanh` stability (`FP_CONTRACT OFF`) |
| **MoE Router Weights (`L0–L23`)** | `layers.{0..23}.mlp.gate.weight` (`[128, 2304]`) | `BF16` | `14,155,776 B` | Prevents Top-8 expert flip drift |
| **All 4 `SConv(k=4)` Modules** | `attn_sconv`, `mlp_sconv`, local `k/v_sconv.weight`, global `k/v_sconv.{static_w, weight_proj}` | `BF16` | `2,457,600 B` | High dynamic range (up to `15.125`) & recursive state sensitivity |
| **RelPos, L2-Clip & Token-Dependent Sink** | `wr_du`, `rel_l2_clip.scale`, `rel_logits_proj.proj`, `q_l2_clip.scale`, `attn_sink_proj` | `BF16` | `46,073,856 B` | Softmax logit geometry & long-context 1M retrieval stability |
| **`DSpark` Fusion, Norms & Entire `markov_head`** | `fuse_weight [4,4]`, `mask_embed`, `norm`, all 3 layers' `{dflare,input,post_attn,q,k,k_ctx}_norm`, `markov_head.{dflare_norm, markov_w1 [201024,256], rnn_proj.{w,b}, hidden_out.{w,b}}` | `BF16` | `112,032,032 B` | `markov_w1` is a 1-row/tok lookup (`512 B/step`); RNN recurrence & DFlare norms are tiny and sensitive |
| **23-Layer Vision Tower (`Arena 2`)** | All `422` `model.visual.*` tensors | `BF16` | `636,512,256 B` | Runs on 16-core ANE (`FP16`/`BF16`) with `< 1%` DRAM BW |

### 3.2 `turbo-safe` Quantized Tensor Matrix & `B = 1` Decode Savings

| Component | Tensors | `exact` Format | `turbo-safe` Format | Stored (`exact` → `turbo-safe`) | `B = 1` Decode Read (`exact` → `turbo-safe`) |
| :--- | ---: | :--- | :--- | ---: | ---: |
| `L0–L19` MoE Experts | `40` packed | `NVFP4 32×64` | **`NVFP4 32×64` (UNTOUCHED)** | `11.466 GB` → `11.466 GB` | `1.577 GB` → `1.577 GB` |
| `L20–L23` Coda Experts | `8` packed | `MXFP8 64×64` | **`INT8-g64 64×64`** | `4.204 GB` → `4.204 GB` | `0.263 GB` → `0.263 GB` |
| Attention `Q/G/K/V/O` (`L0–L23`) | `120` | `BF16` | **`INT8-g64 64×64`** | `1.246 GB` → `0.642 GB` | `2.491 GB` → `1.285 GB` |
| 201k LM Head (`201,088`-padded) | `1` | `BF16` | **`INT8-g64 64×64`** (`>=200058` `-inf`) | `0.927 GB` → `0.478 GB` | `0.926 GB` → `0.478 GB` |
| Locked Control + RelPos/Clip/Sink | `518` | `BF16 / F32` | **`BF16 / F32` (LOCKED)** | `0.120 GB` → `0.120 GB` | `0.240 GB` → `0.240 GB` |
| **Total Main Target (`B=1`, 48 visits)** | — | — | — | — | **`5.4972 GB` → `3.8419 GB` (`-30.1%`)** |
| `DSpark` 3-Layer Body GEMMs *(27 mats)* | `27` | `BF16` | **`W4-g64 64×64`** (`2,176 B` pkt) | `523.76 MB` → `139.12 MB` | `523.76 MB` → `139.12 MB` / draft step |
| `DSpark` Top-32k Head + LUT + Bitmap | `3` derived | *(uses full 201k)* | **`W4-g64`** (`32,768` valid IDs) | `0 MB` → `40.26 MB` | `477.79 MB` → `40.11 MB` / draft step |

> **CRITICAL Top-32k Draft Head Pinning Rule (Fixing Discrepancy D1)**: The `32,768` entries in `va_mtp_top32k_remap_lut` **MUST** all lie in `[0 .. 200,057]` (`< unpadded_vocab_size`) and **MUST pin all `60` special/tool/image tokens `199,998..200,057`** (including EOS `200006`, `<|end_message|>` `200010`, `<|content_thinking|>` `200008`, `<|content_invoke_tool_json|>` `200049`, image token `200054`) plus ASCII/JSON structural tokens (`{`, `}`, `[`, `]`, `:`, `,`, `"`, `\n`, digits, whitespace) + top-frequency BPE IDs from `0..199,997`. **Never** include `200,058..201,023` (unmapped padding)!

---

## 4. `LayerDescriptor[48]` & `Ink5GlobalDescriptor` GPU VA Table

### 4.1 Exact C++23 / MSL GPU Descriptor Structs (Compiler-Verified, Zero Implicit Padding)

All GPU virtual addresses (`va_*`) are populated at Arena load time as `arena_mtl_buffer.gpuAddress() + record.arena_offset` (or `0` when unused for that visit). `LayerDescriptor[48]` occupies **`24,576 B` (`24 KiB`)** in SLC; `Ink5GlobalDescriptor` occupies **`640 B`** (`5 CL`).

```cpp
// Shared between C++23 host encoder and Metal 4 MSL shaders (device const LayerDescriptor*)
struct alignas(16) LayerDescriptor {
    // --- Input Norms (40 B) ---
    uint64_t va_attn_norm;                 // Local only: BF16 [2304]; 0 on Global
    uint64_t va_q_input_norm;              // Global only: BF16 [2304]; 0 on Local
    uint64_t va_k_input_norm;              // Global only: BF16 [2304]; 0 on Local
    uint64_t va_v_input_norm;              // Global only: BF16 [2304]; 0 on Local
    uint64_t va_mlp_norm;                  // All 48 visits: BF16 [2304]

    // --- AttnRes & Cross-Pass Queries (32 B, ProtectedFP32) ---
    uint64_t va_attn_res_attn_q;           // 0 on L0; F32 [2304] on Local L1..22; F32 [3,2304] on Global L5,11,17,23
    uint64_t va_attn_res_mlp_q;            // F32 [2304] on all 48 visits
    uint64_t va_cross_pass_attn_mlp_q;     // Core P2/P3 only: F32 [2,2304] slice of middle_cycle_cross_pass_queries; else 0
    uint64_t va_cross_pass_kv_q;           // Core P2/P3 only: F32 [2,2304] slice of middle_cycle_cross_pass_kv_queries; else 0

    // --- Rank-64 Pass-Gate Controllers (96 B, BF16, Core P2/P3 only; else 0) ---
    uint64_t va_ctrl_attn_down;            // BF16 [64, 4608]
    uint64_t va_ctrl_attn_forget;          // BF16 [2304, 64]
    uint64_t va_ctrl_attn_gain;            // BF16 [2304, 64]
    uint64_t va_ctrl_k_down;               // BF16 [64, 4608]
    uint64_t va_ctrl_k_forget;             // BF16 [2304, 64]
    uint64_t va_ctrl_k_gain;               // BF16 [2304, 64]
    uint64_t va_ctrl_v_down;               // BF16 [64, 4608]
    uint64_t va_ctrl_v_forget;             // BF16 [2304, 64]
    uint64_t va_ctrl_v_gain;               // BF16 [2304, 64]
    uint64_t va_ctrl_mlp_down;             // BF16 [64, 4608]
    uint64_t va_ctrl_mlp_forget;           // BF16 [2304, 64]
    uint64_t va_ctrl_mlp_gain;             // BF16 [2304, 64]

    // --- Attention Projections (40 B, BF16 in exact / INT8-g64 in turbo-safe) ---
    uint64_t va_wq_du;                     // [3072, 2304]
    uint64_t va_gate_attn;                 // [3072, 2304] (per-element output gate)
    uint64_t va_wk_dv;                     // [1024, 2304]
    uint64_t va_wv_dv;                     // [1024, 2304]
    uint64_t va_wo_ud;                     // [2304, 3072]

    // --- Attention RelPos / L2-Clip / Sink (40 B, BF16 locked) ---
    uint64_t va_wr_du;                     // BF16 [384, 2304]
    uint64_t va_q_l2_clip_scale;           // BF16 [24, 128]
    uint64_t va_rel_l2_clip_scale;         // BF16 [24, 16]
    uint64_t va_rel_logits_proj;           // BF16 [16, 1024]
    uint64_t va_attn_sink_proj;            // BF16 [24, 2304]

    // --- All 4 SConv(k=4) Weights (48 B, BF16 locked) ---
    uint64_t va_attn_sconv;                // BF16 [2304, 1, 4] (tap 3 = current token)
    uint64_t va_mlp_sconv;                 // BF16 [2304, 1, 4] (tap 3 = current token)
    uint64_t va_k_sconv_w;                 // Local: [1024,1,4]; Global: static_w [4,1024] (lag-indexed!)
    uint64_t va_k_sconv_proj;              // Local: 0; Global: weight_proj [32, 2304]
    uint64_t va_v_sconv_w;                 // Local: [1024,1,4]; Global: static_w [4,1024] (lag-indexed!)
    uint64_t va_v_sconv_proj;              // Local: 0; Global: weight_proj [32, 2304]

    // --- MoE Router & Experts (64 B) ---
    uint64_t va_router_weight;             // BF16 [128, 2304]
    uint64_t va_router_bias;               // F32  [128]
    uint64_t va_experts_w13;               // Arena 1 base VA (128 experts, interleaved Gate/Up)
    uint64_t va_experts_w2;                // Arena 1 base VA (128 experts, Down)
    uint64_t va_experts_w13_outer_scale;   // L0..L19: F32 [128] (= amax / 2688.0); L20..L23: 0
    uint64_t va_experts_w2_outer_scale;    // L0..L19: F32 [128] (= amax / 2688.0); L20..L23: 0
    uint64_t va_arena3_w13_int8;           // L0..L19 Arena 3 prefill mirror VA if present; else 0
    uint64_t va_arena3_w2_int8;            // L0..L19 Arena 3 prefill mirror VA if present; else 0

    // --- Expert Strides (16 B) ---
    uint32_t expert_w13_stride_bytes;      // 2,985,984 (NVFP4) | 5,474,304 (MXFP8 / INT8-g64)
    uint32_t expert_w2_stride_bytes;       // 1,492,992 (NVFP4) | 2,737,152 (MXFP8 / INT8-g64)
    uint32_t arena3_w13_stride_bytes;      // 5,317,632 (L0..L19 w/ Arena 3) | 0
    uint32_t arena3_w2_stride_bytes;       // 2,663,424 (L0..L19 w/ Arena 3) | 0

    // --- Logical Visit Topology, Cache & State Indices (16 B) ---
    uint8_t  visit_idx;                    // 0..47
    uint8_t  physical_layer_id;            // 0..23
    uint8_t  stage;                        // 0=PRELUDE, 1=CORE, 2=CODA
    uint8_t  pass_idx;                     // 0 (Prelude/Core-P1/Coda), 1 (Core-P2), 2 (Core-P3)
    uint8_t  is_global;                    // 0=SWA(1024), 1=Global (L5,11,17,23)
    uint8_t  is_3_input;                   // 1 iff (is_global || pass_idx > 0) -> 28 visits; 0 -> 20 visits
    uint8_t  has_controllers;              // 1 iff (stage == CORE && pass_idx > 0) -> 24 visits
    uint8_t  is_dynamic_kv_sconv;          // 1 iff is_global -> 8 visits
    uint8_t  attn_proj_format;             // 0=BF16, 1=INT8_G64
    uint8_t  expert_quant_format;          // 0=NVFP4_32x64, 1=MXFP8_64x64, 2=INT8_G64_64x64
    uint8_t  kv_cache_idx;                 // 0..39 (SWA ring) if !is_global; 0..7 (Global KV) if is_global
    uint8_t  sconv_state_idx;              // 0..47 (indexes all 4 per-visit SConv state caches: 192 total)
    uint8_t  attn_res_block_idx;           // 0..7 (visit_idx / 6)
    uint8_t  is_attn_res_block_end;        // 1 iff (visit_idx % 6 == 5)
    int8_t   attn_res_query_idx;           // -1 for L0; physical_layer_id - 1 for L1..L23
    int8_t   dspark_tap_slot;              // -1=none, 0=V5, 1=V23, 2=V41 (slot 3 = post-norm after V47)

    // --- Flags & Cacheline Tail (120 B -> exact 512 B = 4 CL) ---
    uint32_t visit_flags;                  // b0:GLOBAL, b1:3_INPUT, b2:CONTROLLERS, b3:DYN_SCONV, b4:HAS_ARENA3, b5:SKIP_ATTN_RES_ATTN(L0)
    uint32_t cross_pass_query_row_offset;  // 2*(physical_layer_id - 6) on Core P2/P3; 0xFFFFFFFF otherwise
    uint64_t _pad[14];
};
static_assert(sizeof(LayerDescriptor) == 512);
static_assert(sizeof(LayerDescriptor) * 48 == 24576); // Exact 24 KiB

struct alignas(16) DSparkLayerDescriptor {
    uint64_t va_dflare_norm, va_input_layernorm, va_post_attn_layernorm;
    uint64_t va_q_norm, va_k_norm, va_k_norm_ctx;
    uint64_t va_q_proj, va_k_proj, va_v_proj, va_k_proj_ctx, va_v_proj_ctx, va_o_proj;
    uint64_t va_gate_proj, va_up_proj, va_down_proj;
    uint32_t layer_idx;          // 0, 1, 2
    uint32_t is_local_swa;       // 1 for layers 0 & 2; 0 for layer 1
    uint32_t weight_format;      // 1=BF16 (exact), 7=W4_G64 (turbo-safe)
    uint32_t reserved0;
    uint64_t _pad;
};
static_assert(sizeof(DSparkLayerDescriptor) == 144);

struct alignas(16) Ink5GlobalDescriptor {
    uint64_t va_embed;                     // BF16 [201024, 2304]
    uint64_t va_embed_norm;                // BF16 [2304]
    uint64_t va_attn_res_output_query;     // F32  [2304]
    uint64_t va_final_norm;                // BF16 [2304]
    uint64_t va_lm_head;                   // BF16 or INT8-g64 [201088, 2304]
    uint64_t va_layer_descriptors;         // VA of LayerDescriptor[48]
    // DSpark / MTP top-level & Markov RNN head
    uint64_t va_mtp_fuse_weight;           // BF16 [4, 4]
    uint64_t va_mtp_mask_embed;            // BF16 [2304]
    uint64_t va_mtp_norm;                  // BF16 [2304]
    uint64_t va_mtp_markov_dflare_norm;    // BF16 [2304]
    uint64_t va_mtp_markov_w1;             // BF16 [201024, 256]
    uint64_t va_mtp_markov_rnn_proj_w;     // BF16 [768, 5120]
    uint64_t va_mtp_markov_rnn_proj_b;     // BF16 [768]
    uint64_t va_mtp_markov_hidden_out_w;   // BF16 [2304, 256]
    uint64_t va_mtp_markov_hidden_out_b;   // BF16 [2304]
    uint64_t va_mtp_top32k_head;           // W4-g64 [32768, 2304] (0 in exact)
    uint64_t va_mtp_top32k_remap_lut;      // U32 [32768] valid IDs in [0..200057] (0 in exact)
    uint64_t va_mtp_top32k_bitmap;         // U32 [6272] (200,058 bits = 25,088 B) for xgrammar guard
    uint32_t lm_head_format;               // 1=BF16, 5=INT8_G64
    uint32_t lm_head_padded_rows;          // 201088
    uint32_t valid_vocab_limit;            // 200058 (hard-mask vocab_id >= 200058 to -inf!)
    int32_t  dspark_post_norm_tap_slot;    // 3 (captured after model.llm.norm following V47)
    DSparkLayerDescriptor mtp_layers[3];   // 432 B
    uint64_t _pad[6];
};
static_assert(sizeof(Ink5GlobalDescriptor) == 640);
```

### 4.2 Verified `DSpark` Tap Indexing (`target_layer_ids = [5, 23, 41, 48]`)

Confirmed against official SGLang (`Inkling2CausalLLM` `_capture()` before layer) and empirically verified on `model/` (`KL = 0.0009` vs `0.522`, `7/7` exact JSON match):

- **`5` → Tap Slot `0`**: Pre-`V5` hidden state = **output of 0-based `V4` (`L4`)** (`dspark_tap_slot = 0` on `V4`).
- **`23` → Tap Slot `1`**: Pre-`V23` hidden state = **output of 0-based `V22` (`L10` Pass 2)** (`dspark_tap_slot = 1` on `V22`).
- **`41` → Tap Slot `2`**: Pre-`V41` hidden state = **output of 0-based `V40` (`L16` Pass 3)** (`dspark_tap_slot = 2` on `V40`).
- **`48` → Tap Slot `3`**: **Post-final-norm hidden state** (`model.llm.norm(attn_res_output(blocks))` after `V47 = L23`), written via `Ink5GlobalDescriptor::dspark_post_norm_tap_slot = 3`.

**Default & Override Contract**: `Ink5ModelConfig::mtp_tap_index_mode` defaults to **`1`** (`post-{V4, V22, V40}` + `post-final-norm(48)`, matching SGLang & empirical parity); mode `0` (`post-{V5, V23, V41}` + `post-final-norm(48)`) remains selectable via `--tap-mode 0` or `resolve_gpu_descriptors(..., override)` for ablations. Metal kernels never hardcode tap indices — they read `LayerDescriptor::dspark_tap_slot` and `Ink5GlobalDescriptor::dspark_post_norm_tap_slot`.

> **Metal 4.1 Hardware Alignment Note (`docs/env_capabilities.md`)**: Every `va_*` field uses `octoling::GPUAddress` (`uint64_t`), bound via `MTL4ArgumentTable::setAddress:atIndex:` inside a single permanent `MTLResidencySet` (107.52 GiB `recommendedMaxWorkingSetSize` on M5 Max). In MSL 4.1 (`MTLLanguageVersion4_1`), Arena 1's `[1, 32]` UE8M0 MXFP8 layout directly maps to `tensor_blockwise<tensor_plane_scales, metal_fp8_ue8m0_format, 32, 1>`, and `INK5_FMT_NVFP4_PKT_32x64` pairs cleanly with `metal_fp4_e2m1_format` + `metal_fp8_e4m3_format` (remembering non-`const` `tensor<device T, ..., tensor_inline>` for Apple MPP `matmul2d`).

### 4.3 Complete 48-Visit `LayerDescriptor[48]` Schedule Table

- **SConv State Indexing**: `sconv_state_idx = visit_idx` (`0..47`) indexes **4 independent per-visit BF16 state buffers** per sequence: `attn_sconv_state[48][3][2304]`, `mlp_sconv_state[48][3][2304]`, `k_sconv_state[48][3][1024]`, `v_sconv_state[48][3][1024]` (`192` buffers total = **`1,872 KiB` / `1.828 MiB` BF16/seq**).
- **3-Input Rule**: `is_3_input = is_global || (pass_idx > 0)` → **`28` 3-input visits** (`8` Global across all passes + `20` Local in Core Passes 2 & 3) and **`20` 1-input visits** (`5` Prelude Local + `10` Core Pass 1 Local + `5` Coda Local).

| `visit` | `phys` | `stage` | `pass` | `glob` | `3in` | `ctrl` | `dyn_sc` | `kv_cache` | `sconv` | `blk` | `blk_end` | `ar_q_idx` | `cp_row` | `moe_fmt` | `tap` |
| :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- | :-: |
| `0` | `L0` | `PRE` | `0` | `0` | `0` | `0` | `0` | `SWA[0]` | `0` | `0` | `0` | `-1` *(skip)* | `—` | `NVFP4` | `-1` |
| `1` | `L1` | `PRE` | `0` | `0` | `0` | `0` | `0` | `SWA[1]` | `1` | `0` | `0` | `0` | `—` | `NVFP4` | `-1` |
| `2` | `L2` | `PRE` | `0` | `0` | `0` | `0` | `0` | `SWA[2]` | `2` | `0` | `0` | `1` | `—` | `NVFP4` | `-1` |
| `3` | `L3` | `PRE` | `0` | `0` | `0` | `0` | `0` | `SWA[3]` | `3` | `0` | `0` | `2` | `—` | `NVFP4` | `-1` |
| **`4`** | `L4` | `PRE` | `0` | `0` | `0` | `0` | `0` | `SWA[4]` | `4` | `0` | `0` | `3` | `—` | `NVFP4` | **`0`** |
| `5` | **`L5`** | `PRE` | `0` | **`1`** | **`1`** | `0` | **`1`** | **`GLOB[0]`** | `5` | `0` | **`1`** | **`4` `[3,d]`** | `—` | `NVFP4` | `-1` |
| `6` | `L6` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[5]` | `6` | `1` | `0` | `5` | `—` | `NVFP4` | `-1` |
| `7` | `L7` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[6]` | `7` | `1` | `0` | `6` | `—` | `NVFP4` | `-1` |
| `8` | `L8` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[7]` | `8` | `1` | `0` | `7` | `—` | `NVFP4` | `-1` |
| `9` | `L9` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[8]` | `9` | `1` | `0` | `8` | `—` | `NVFP4` | `-1` |
| `10` | `L10` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[9]` | `10` | `1` | `0` | `9` | `—` | `NVFP4` | `-1` |
| `11` | `L11` | `CORE` | `0` | **`1`** | **`1`** | `0` | **`1`** | **`GLOB[1]`** | `11` | `1` | **`1`** | **`10` `[3,d]`** | `—` | `NVFP4` | `-1` |
| `12` | `L12` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[10]` | `12` | `2` | `0` | `11` | `—` | `NVFP4` | `-1` |
| `13` | `L13` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[11]` | `13` | `2` | `0` | `12` | `—` | `NVFP4` | `-1` |
| `14` | `L14` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[12]` | `14` | `2` | `0` | `13` | `—` | `NVFP4` | `-1` |
| `15` | `L15` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[13]` | `15` | `2` | `0` | `14` | `—` | `NVFP4` | `-1` |
| `16` | `L16` | `CORE` | `0` | `0` | `0` | `0` | `0` | `SWA[14]` | `16` | `2` | `0` | `15` | `—` | `NVFP4` | `-1` |
| `17` | `L17` | `CORE` | `0` | **`1`** | **`1`** | `0` | **`1`** | **`GLOB[2]`** | `17` | `2` | **`1`** | **`16` `[3,d]`** | `—` | `NVFP4` | `-1` |
| `18` | `L6` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[15]` | `18` | `3` | `0` | `5` | `0` | `NVFP4` | `-1` |
| `19` | `L7` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[16]` | `19` | `3` | `0` | `6` | `2` | `NVFP4` | `-1` |
| `20` | `L8` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[17]` | `20` | `3` | `0` | `7` | `4` | `NVFP4` | `-1` |
| `21` | `L9` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[18]` | `21` | `3` | `0` | `8` | `6` | `NVFP4` | `-1` |
| **`22`** | `L10` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[19]` | `22` | `3` | `0` | `9` | `8` | `NVFP4` | **`1`** |
| `23` | **`L11`** | `CORE` | `1` | **`1`** | **`1`** | **`1`** | **`1`** | **`GLOB[3]`** | `23` | `3` | **`1`** | **`10` `[3,d]`** | `10` | `NVFP4` | `-1` |
| `24` | `L12` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[20]` | `24` | `4` | `0` | `11` | `12` | `NVFP4` | `-1` |
| `25` | `L13` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[21]` | `25` | `4` | `0` | `12` | `14` | `NVFP4` | `-1` |
| `26` | `L14` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[22]` | `26` | `4` | `0` | `13` | `16` | `NVFP4` | `-1` |
| `27` | `L15` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[23]` | `27` | `4` | `0` | `14` | `18` | `NVFP4` | `-1` |
| `28` | `L16` | `CORE` | `1` | `0` | **`1`** | **`1`** | `0` | `SWA[24]` | `28` | `4` | `0` | `15` | `20` | `NVFP4` | `-1` |
| `29` | `L17` | `CORE` | `1` | **`1`** | **`1`** | **`1`** | **`1`** | **`GLOB[4]`** | `29` | `4` | **`1`** | **`16` `[3,d]`** | `22` | `NVFP4` | `-1` |
| `30` | `L6` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[25]` | `30` | `5` | `0` | `5` | `0` | `NVFP4` | `-1` |
| `31` | `L7` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[26]` | `31` | `5` | `0` | `6` | `2` | `NVFP4` | `-1` |
| `32` | `L8` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[27]` | `32` | `5` | `0` | `7` | `4` | `NVFP4` | `-1` |
| `33` | `L9` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[28]` | `33` | `5` | `0` | `8` | `6` | `NVFP4` | `-1` |
| `34` | `L10` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[29]` | `34` | `5` | `0` | `9` | `8` | `NVFP4` | `-1` |
| `35` | `L11` | `CORE` | `2` | **`1`** | **`1`** | **`1`** | **`1`** | **`GLOB[5]`** | `35` | `5` | **`1`** | **`10` `[3,d]`** | `10` | `NVFP4` | `-1` |
| `36` | `L12` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[30]` | `36` | `6` | `0` | `11` | `12` | `NVFP4` | `-1` |
| `37` | `L13` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[31]` | `37` | `6` | `0` | `12` | `14` | `NVFP4` | `-1` |
| `38` | `L14` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[32]` | `38` | `6` | `0` | `13` | `16` | `NVFP4` | `-1` |
| `39` | `L15` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[33]` | `39` | `6` | `0` | `14` | `18` | `NVFP4` | `-1` |
| **`40`** | `L16` | `CORE` | `2` | `0` | **`1`** | **`1`** | `0` | `SWA[34]` | `40` | `6` | `0` | `15` | `20` | `NVFP4` | **`2`** |
| `41` | **`L17`** | `CORE` | `2` | **`1`** | **`1`** | **`1`** | **`1`** | **`GLOB[6]`** | `41` | `6` | **`1`** | **`16` `[3,d]`** | `22` | `NVFP4` | `-1` |
| `42` | `L18` | `CODA` | `0` | `0` | `0` | `0` | `0` | `SWA[35]` | `42` | `7` | `0` | `17` | `—` | `NVFP4` | `-1` |
| `43` | `L19` | `CODA` | `0` | `0` | `0` | `0` | `0` | `SWA[36]` | `43` | `7` | `0` | `18` | `—` | `NVFP4` | `-1` |
| `44` | `L20` | `CODA` | `0` | `0` | `0` | `0` | `0` | `SWA[37]` | `44` | `7` | `0` | `19` | `—` | `MX8/I8` | `-1` |
| `45` | `L21` | `CODA` | `0` | `0` | `0` | `0` | `0` | `SWA[38]` | `45` | `7` | `0` | `20` | `—` | `MX8/I8` | `-1` |
| `46` | `L22` | `CODA` | `0` | `0` | `0` | `0` | `0` | `SWA[39]` | `46` | `7` | `0` | `21` | `—` | `MX8/I8` | `-1` |
| `47` | `L23` | `CODA` | `0` | **`1`** | **`1`** | `0` | **`1`** | **`GLOB[7]`** | `47` | `7` | **`1`** | **`22` `[3,d]`** | `—` | `MX8/I8` | `-1`* |

*\*Post-`V47` final stage executes `attn_res.output_query` → `model.llm.norm` and writes **`DSpark` Tap Slot `3`** (`index = 48`) before projecting through `va_lm_head` (`201,088` rows, FP32 output, `final_logit_softcapping = 30.0`, hard-masking `vocab_id >= 200,058` to `-inf`).*
