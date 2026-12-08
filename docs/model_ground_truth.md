# `Inkling 2 Mini` Checkpoint Ground-Truth Specification & Plan Reconciliation

**Checkpoint Source**: `./model` → `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`  
**Reconciled Against**: [inkling2_m5max_inference_plan.md](../inkling2_m5max_inference_plan.md)  
**Verification Method**: Direct read-only inspection of every config/tokenizer JSON file, `tiktoken/tokenizer.model`, both `.safetensors` binary headers (without loading 20 GB into RAM), and targeted byte-slice verification of quantization scales, padding rows, and SConv tap weights.

---

## Executive Summary & Critical Discrepancies vs. Plan

Every structural, numerical, and sizing discrepancy between the actual checkpoint in `model/` and [inkling2_m5max_inference_plan.md](../inkling2_m5max_inference_plan.md) is summarized below (details in Sections 1–5):

| # | Severity | Area | Plan Assumption ([inkling2_m5max_inference_plan.md](../inkling2_m5max_inference_plan.md)) | Verified Checkpoint Ground Truth |
| :-: | :--- | :--- | :--- | :--- |
| **D1** | **CRITICAL** | **Tokenizer & Special Tokens vs. Padding** | Lines 12, 128, 146: `200,058 real + 966 special/tool tokens`; pin `200,058..201,023` in Top-32k head; mask only `vocab_id >= 201,024`. | **Backwards!** Real BPE = **`199,998`** (`0..199,997`); all **`60`** special/tool/unused tokens are **`199,998..200,057`** (including EOS `200006`, `<|end_message|>` `200010`, image placeholder `<|unused_200054|>` `200054`, tool tokens `200049`/`200057`). IDs **`200,058..201,023` (`966` rows)** are **unmapped vocab padding** — AND their rows in `embed.weight`, `unembed.weight`, and `markov_w1.weight` are **100% non-zero** (`max_abs = 0.1045` in `unembed`). Top-32k MUST pin `199,998..200,057`, and logit masking must guard `vocab_id >= 200,058` (`unpadded_vocab_size`). |
| **D2** | **CRITICAL** | **Missing Softcaps (`MLP` & Final Logits)** | Not mentioned anywhere in the plan. | `config.json` specifies three mandatory softcaps: **`final_logit_softcapping = 30.0`**, **`mlp_gate_softcap = 4.0`**, **`mlp_up_softcap = 25.0`**. Omitting these breaks Tier 1 parity immediately. |
| **D3** | **CRITICAL** | **Missing `embed_norm` & Global `q/k/v_input_norm`** | Not mentioned in the plan. | Main LLM has **`model.llm.embed_norm.weight [2304]`** BF16. Local layers (20) use `attn_norm.weight [2304]`, whereas **Global layers (`L5, L11, L17, L23`) have NO `attn_norm` and instead use 3 distinct input norms**: `q_input_norm.weight`, `k_input_norm.weight`, `v_input_norm.weight` (`[2304]` each). |
| **D4** | **CRITICAL** | **3-Input `Q/K/V` Split on Global Layers in Pass 1 / Prelude / Coda** | Lines 21, 136: Pass 1 shares one QKV input; only Passes 2 & 3 split into 3 inputs (`x_Q, x_K, x_V`). | **`model.llm.attn_res.attn_queries.{4,10,16,22}`** (corresponding to Global `L5, L11, L17, L23`, since `attn_queries` is indexed `layer - 1` for `L1..L23`) have shape **`[3, 2304]` F32** (vs. `[2304]` on the 19 local layers). Thus **Global layers (`L5, L11, L17, L23`) have 3 distinct `Q/K/V` inputs EVEN in Pass 1, Prelude (`L5`), and Coda (`L23`)**! |
| **D5** | **CRITICAL** | **4 SConvs/Layer (Not 1–2) & Dynamic Global KV-SConv** | Lines 16, 156: `48 per-visit conv-state caches (~576 KiB BF16/seq)` (counts only `2048` ch/visit = K+V). | Every layer has **FOUR `SConv(k=4)` modules**: `attn_sconv [2304,1,4]`, `mlp_sconv [2304,1,4]`, `attn.k_sconv`, `attn.v_sconv` (`6,656` channels/visit total → **`1,872 KiB` = `1.83 MiB` BF16/seq**, **3.25×** larger than `576 KiB`!). Furthermore, on the **4 Global layers (`L5, L11, L17, L23`)**, `k_sconv` and `v_sconv` are **input-conditioned dynamic convolutions** (`static_w [4, 1024]` + `weight_proj [32, 2304]` for 8 KV heads × 4 taps), NOT static `Conv1d [1024, 1, 4]`! Also note tap-order reversal between `[C,1,4]` (peak at tap 3) and `static_w [4,1024]` (peak at taps 0–1). |
| **D6** | **CRITICAL** | **Attention RelPos (`wr_du`), Q/Rel L2-Clip, Log-Scaling, Input-Dependent Sink & No RoPE** | Lines 16, 45, 90: Generic "L2-clipped learned relative position logits" and "learned attention sink"; `Q/G/K/V/O` only in budget. | Main LLM has **NO RoPE** (`rope_theta` absent in `text_config`). Attention adds: **`wr_du.weight [384, 2304]`** (`24 × 16`), **`rel_l2_clip.scale [24, 16]`** (`rel_l2_clip_threshold = 8.0`), **`rel_logits_proj.proj [16, 1024]`** (`rel_extent = 1024`, shared across heads), **`q_l2_clip.scale [24, 128]`** (`qk_l2_clip_threshold = 22.627416997969522` $= 16\sqrt{2}$), **`log_scaling_n_floor = 8192` / `log_scaling_alpha = 0.1`**, and **input-dependent** **`attn_sink_proj.weight [24, 2304]`** (linear projection per token, NOT static per-head scalar!). `gate_attn.weight [3072, 2304]` is a separate per-element matrix. Adds **`92.15 MB`** DRAM read per token across 48 visits. |
| **D7** | **CRITICAL** | **`DSpark` / MTP (`mtp.safetensors`) Actual Architecture** | Lines 22, 144–148: `4d → d` linear tap fusion, W4 3-layer body (`179 MB`), Top-32k W4 head (`38 MB`). | `mtp.safetensors` (`635.80 MB`, 54 BF16 tensors, **separate file** not in `model.safetensors.index.json`) is a **DFlare + Markov RNN block-diffusion drafter** (`block_size = 8`, `rope_theta = 1e6`, `local_layer_ids = [0, 2]`, `sliding_window_size = 1024`, `target_layer_ids = [5, 23, 41, 48]`): (a) tap fusion is **`fuse_weight [4, 4]`** (32 B, NOT a `4d → d` linear matrix!), feeding 4 `dflare_norm`s (3 layers + `markov_head`); (b) each layer has **cross-context projections** `k_proj_ctx`, `v_proj_ctx`, `k_norm_ctx` plus QK-Norm `q_norm`, `k_norm`; (c) includes **`mask_embed [2304]`**; (d) includes **`markov_head`** (`markov_head_type = "rnn_hidden"`, `markov_rank = 256`, **`markov_w1 [201024, 256]` = `102.92 MB`**, `rnn_proj [768, 5120]`, `hidden_out [2304, 256]`); (e) 3 layers = `523.81 MB` BF16 (`~131 MB` at W4, not `179 MB`); shares main LLM `unembed.weight`. |
| **D8** | **CRITICAL** | **NVFP4 `fouroversix_mae` Activation Quant & `amax_denominator` Format** | Lines 22, 127, 170: Mentions NVFP4 W4A4/W4A16 and E4M3/FP32 scales. | `hf_quant_config.json` reveals exact scale parameterization: `weight_scale_format = "amax_denominator"`, storing per-expert FP32 `weight_amax [128]` + scalar FP32 `weight_outer_scale_denominator [1]` = **`2688.0`** ($= 448 \times 6$) across all `L0–L19`, so `outer_scale = amax / 2688.0`. Required reference activation quant uses **`scale_selection_rule = "fouroversix_mae"`** (`per_token` amax, `block_size = 16`, `nvfp4_e2m1`, `float8_e4m3fn` scales). |
| **D9** | **ARCHITECTURAL** | **MXFP8 Scale Granularity (`[1, 32]` Actual vs. `[32, 32]` Config)** | Plan assumes standard MXFP8 (`8.25 b/w`). | `hf_quant_config.json` reports `"weight_block_shape": [32, 32]` for `L20–L23`, **but the actual safetensors scale tensors** (`w13_weight_scale [128, 2304, 72]`, `w2_weight_scale [128, 2304, 36]`, `U8` UE8M0) have **distinct per-row scales** verified byte-for-byte (`[1, 32]` along K, exact `8.25 b/w`). |
| **D10** | **MEMORY / SIZING** | **Pass-Gate Storage, Traffic & Loop Visit Count** | Line 18: "On Passes 2 & 3 (`36` visits)"; Line 22/46: "`~170 MB` BF16 across 24 looped visits"; Control plane `~0.21 GB`. | Passes 2 & 3 = **`24` visits** (`2 × 12`, not `36`). There are only **12 physical controller sets** (`L6–L17`, shared across Passes 2 & 3): **`56.62 MB` stored on disk**, **`113.25 MB` DRAM read across 24 visits** (NOT `~170 MB`!). Total locked control-plane decode traffic = **`147.99 MB`** (`~0.148 GB`, not `~0.21 GB`). |
| **D11** | **MEMORY / SIZING** | **Arena 1 & Arena 2 Sizes + Decode Read Total** | Line 122–123: Arena 1 `~16.5 GB`, Arena 2 `~0.8 GB`; Line 45/48: Attn `1.81–2.49 GB`, Total `~5.1–5.5 GB`. | Exact Arena sizes (`exact`): **Arena 0 = `3.855 GB`** (plan `~3.9 GB`), **Arena 1 = `15.670 GB`** (plan `~16.5 GB`, `-830 MB`), **Arena 2 (ViT) = `0.637 GB`** (plan `~0.8 GB`, `-163 MB`). Exact `B=1` 48-visit decode read = **`5.4972 GB` (`5.1197 GiB`)** (Attn total = `2.584 GB` incl. `wr_du`/sink/relpos). |
| **D12** | **METADATA** | **Config Filenames & Vision Config Nuances** | Brief mentions `preprocessor_config.json` and custom `*.py` files; plan omits ViT LayerScale & patch dim. | Actual filename is **`processor_config.json`** (no `preprocessor_config.json`), and **no `*.py` modeling files** exist in `model/`. Vision Tower uses `native_patch_size = 20`, `patch_embedding.weight [1024, 1200]` (`3×20×20`, despite `temporal_patch_size = 2` in config), `posemb_grid_size = 32`, `ln_pre`, **LayerScale (`ls_1.gamma`, `ls_2.gamma`)**, and `adapter_merge_size = 2` (`4096 → 4096 → 2304`, bias-free). |

---

## 1. Directory Listing & Configuration Files

### 1.1 Resolved Directory Listing of `model/`

Symlink: `./model` → `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`

| File / Directory | Resolved Size (Bytes) | Human Size | Notes |
| :--- | ---: | ---: | :--- |
| `model-00001-of-00001.safetensors` | `19,526,019,168` | `19.526 GB` (`18.185 GiB`) | Main LLM + Vision Tower (`1,244` tensors) |
| `mtp.safetensors` | `635,801,416` | `635.80 MB` (`606.35 MiB`) | Separate DSpark / MTP draft model (`54` tensors) |
| `tokenizer.json` | `26,178,678` | `26.18 MB` | HF `PreTrainedTokenizerFast` BPE (`200,058` tokens) |
| `tiktoken/tokenizer.model` | `3,386,494` | `3.39 MB` | Identical `200,058`-token tiktoken BPE table |
| `model.safetensors.index.json` | `109,300` | `109.3 KB` | Maps `1,244` main tensors only (`mtp.safetensors` excluded) |
| `hf_quant_config.json` | `67,924` | `67.9 KB` | `quant_method: "inkling2"`, lists `1,116` main + `54` MTP tensors |
| `README.md` | `55,148` | `55.1 KB` | Model card (release date Nov 20, 2026, Apache 2.0) |
| `tokenizer_config.json` | `13,235` | `13.2 KB` | Special tokens, `added_tokens_decoder`, `response_template` |
| `chat_template.jinja` | `6,868` | `6.87 KB` | Role/tool/thinking-effort/image Jinja template |
| `config.json` | `2,722` | `2.72 KB` | `Inkling2LoopForConditionalGeneration` config |
| `.eval_results/Inkling-2-Mini.yaml` | `2,293` | `2.29 KB` | Benchmark results metadata |
| `.gitattributes` | `1,570` | `1.57 KB` | Git LFS patterns |
| `special_tokens_map.json` | `529` | `529 B` | 15 `additional_special_tokens`, `eos_token`, `pad_token` |
| `processor_config.json` | `461` | `461 B` | `Inkling2Processor` / `Inkling2ImageProcessor` |
| `generation_config.json` | `98` | `98 B` | Default sampling params, EOS/PAD IDs |

- **Custom `*.py` modeling files**: **None** present anywhere in `model/`.
- **`preprocessor_config.json`**: **Not present**; image preprocessing config is inside `processor_config.json`.
- **Combined weight files on disk**: `20,161,820,584` bytes (`20.1618 GB` / `18.7772 GiB`); combined tensor data payload = `20,161,666,496` bytes (`20.1617 GB` / `18.7770 GiB`).

### 1.2 Exact Contents of `config.json`

File: [config.json](../model/config.json)

```json
{
  "dtype": "bfloat16",
  "architectures": [
    "Inkling2LoopForConditionalGeneration"
  ],
  "model_type": "inkling2_loop",
  "eos_token_id": 200006,
  "text_config": {
    "model_type": "inkling2_loop_text",
    "model_max_length": 1048576,
    "torch_dtype": "bfloat16",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "q_bias": false,
    "o_bias": false,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-06,
    "use_value_norm_no_gamma": true,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
    "sconv_kernel_size": 4,
    "unpadded_vocab_size": 200058,
    "final_logit_softcapping": 30.0,
    "swa_head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "sliding_window_size": 1024,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "n_shared_experts": 0,
    "intermediate_size": 1152,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": true,
    "loop_config": {
      "core_start": 6,
      "core_end": 18,
      "num_passes": 3,
      "gate_rank": 64,
      "is_varloop": false
    }
  },
  "vision_config": {
    "model_type": "inkling2_vision",
    "text_hidden_size": 2304,
    "temporal_patch_size": 2,
    "native_patch_size": 20,
    "adapter_merge_size": 2,
    "projection_hidden_dim": 4096,
    "projector_bias": false,
    "hidden_size": 1024,
    "num_hidden_layers": 23,
    "num_attention_heads": 16,
    "mlp_ratio": 4.0,
    "posemb_grid_size": 32,
    "layer_norm_eps": 1e-05
  },
  "mtp_config": {
    "hidden_size": 2304,
    "num_hidden_layers": 3,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 9216,
    "max_position_embeddings": 1048576,
    "torch_dtype": "bfloat16",
    "q_bias": false,
    "o_bias": false,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "local_layer_ids": [0, 2],
    "sliding_window_size": 1024,
    "block_size": 8,
    "markov_rank": 256,
    "markov_head_type": "rnn_hidden",
    "target_layer_ids": [5, 23, 41, 48]
  },
  "quantization_config": {
    "quant_method": "modelopt",
    "quant_algo": "NVFP4"
  }
}
```

### 1.3 Exact Contents of `generation_config.json`, `processor_config.json`, `special_tokens_map.json`

**`generation_config.json`** ([generation_config.json](../model/generation_config.json)):
```json
{
  "do_sample": true,
  "temperature": 1.0,
  "eos_token_id": 200006,
  "pad_token_id": 199999
}
```

**`processor_config.json`** ([processor_config.json](../model/processor_config.json)):
```json
{
  "image_processor": {
    "do_convert_rgb": true,
    "do_normalize": true,
    "do_rescale": true,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "Inkling2ImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "rescale_factor": 0.00392156862745098,
    "size": {
      "height": 40,
      "width": 40
    }
  },
  "image_token": "<|unused_200054|>",
  "processor_class": "Inkling2Processor"
}
```
*(Note: `size: {height: 40, width: 40}` = `2 × native_patch_size(20)` = 1 merged `2×2` visual token minimum; `README.md` specifies optimal image dimensions `40px` to `4096px`.)*

**`special_tokens_map.json`** ([special_tokens_map.json](../model/special_tokens_map.json)):
```json
{
  "additional_special_tokens": [
    "<|endoftext|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_image|>",
    "<|content_model_end_sampling|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_tool_error|>",
    "<|content_xml|>",
    "<|begin_of_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>"
  ],
  "eos_token": "<|content_model_end_sampling|>",
  "pad_token": "<|endoftext|>"
}
```

### 1.4 Summary of `tokenizer_config.json`, `chat_template.jinja`, and `hf_quant_config.json`

- **`tokenizer_config.json`** ([tokenizer_config.json](../model/tokenizer_config.json)):
  - `tokenizer_class`: `"PreTrainedTokenizerFast"`, `model_max_length`: `1048576`, `clean_up_tokenization_spaces`: `false`, `fix_mistral_regex`: `false`.
  - `eos_token`: `"<|content_model_end_sampling|>"` (`200006`), `pad_token`: `"<|endoftext|>"` (`199999`), **no `bos_token` field**.
  - `extra_special_tokens`: maps 15 short names to the 15 named special tokens above.
  - `added_tokens_decoder`: exact 60 entries (`199998`..`200057`), all `special: true`, `single_word/lstrip/rstrip/normalized: false`.
  - `response_template`:
    - `defaults`: `{"role": "assistant"}`
    - `start_anchor_pattern`: `"<\\|end_message\\|>|<\\|content_model_end_sampling\\|>"`
    - `reasoning_content`: open `(?:<\|message_model\|>[^<]*)?<\|content_thinking\|>`, close `<|end_message|>`
    - `content`: open `(?:<\|message_model\|>[^<]*)?<\|content_(?:text|tool_error|invoke_tool_text)\|>`, close `<|end_message|>`
    - `tool_calls`: open `(?:<\|message_model\|>[^<]*)?<\|content_invoke_tool_json\|>`, close `<|end_message|>`, JSON `{"name": ..., "args": ...}` → `{type: "function", function: {name, arguments}}`.
- **`chat_template.jinja`** ([chat_template.jinja](../model/chat_template.jinja)):
  - Effort map: `{"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}` (default `0.9`, range `[0.0, 0.99]`). Emits `<|message_system|><|content_text|>Thinking effort level: {num}<|end_message|>` before the first non-system message.
  - Tool declarations emitted first: `<|message_system|>tool_declare<|content_xml|>{compact_sorted_json}<|end_message|>`.
  - Roles: `user` → `<|message_user|>`, `assistant` → `<|message_model|>`, `system` → `<|message_system|>`, `tool` → `<|message_tool|>` (suffixed with tool/assistant `name` when present).
  - Image parts (allowed for `user` and `tool` only; audio rejected): `<|content_image|><|unused_200054|><|end_message|>`.
  - Tool invocations: `<|message_model|>{fn.name}<|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>`.
  - Every `assistant` turn ends with `<|content_model_end_sampling|>` (EOS = `200006`). Does **not** emit `<|begin_of_text|>`.
- **`hf_quant_config.json`** ([hf_quant_config.json](../model/hf_quant_config.json)):
  - `"quant_method": "inkling2"`. Covers all `1,116` main non-scale tensors in 5 parameter groups + all `54` MTP tensors in 1 group (remaining `128` tensors in `model-00001-of-00001.safetensors` are the NVFP4/MXFP8 scale/amax/outer-scale-denominator auxiliary tensors):

| Section | Group | Tensors | `compute_dtype` | `output_dtype` | `fwd_output_dtype` | `weight_block_shape` | `weight_transform` | `required_activation_quantization` |
| :--- | :---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `model` | 0 | `74` | `float32` | `float32` | — | `[]` | `cast` | `null` (`attn_res.*`, `mlp.gate.bias`, `middle_cycle_cross_pass_*`) |
| `model` | 1 | `993` | `bfloat16` | `bfloat16` | — | `[]` | `cast` | `null` (embed, norms, attn, SConvs, controllers, router weights, all visual) |
| `model` | 2 | `40` | `nvfp4` | `uint8` | — | `[1, 16]` | `nvfp4_nearest` (`weight_scale_format: "amax_denominator"`) | `nvfp4_e2m1`, `block_size: 16`, `amax_type: "per_token"`, `rounding: "nearest"`, `scale_dtype: "float8_e4m3fn"`, `scale_selection_rule: "fouroversix_mae"` (`L0–L19` `w13_weight`, `w2_weight`) |
| `model` | 3 | `8` | `mxfp8` | `float8_e4m3fn` | — | `[32, 32]` *(config)* / **`[1, 32]` *(actual)*** | `mxfp8_nearest` | `mxfp8_e4m3`, `block_size: 32`, `rounding: "nearest"`, `scale_dtype: "ue8m0"` (`L20–L23` `w13_weight`, `w2_weight`) |
| `model` | 4 | `1` | `bfloat16` | `bfloat16` | **`float32`** | `[]` | `cast` | `null` (`model.llm.unembed.weight`) |
| `mtp` | 0 | `54` | `bfloat16` | `bfloat16` | — | `[]` | `cast` | `null` (all 54 tensors in `mtp.safetensors`) |

---

## 2. Complete Safetensors Tensor Inventory & Quantization Spec

### 2.1 File Headers, Alignment & Dtype Summary

| File | Header Bytes | Data Start Offset | Contiguous / Gaps | Tensor Count | Payload Bytes | `index.json` Listed? |
| :--- | ---: | ---: | :--- | ---: | ---: | :---: |
| `model-00001-of-00001.safetensors` | `148,408` | `148,416` (`0 mod 64`) | Contiguous, `0` gaps, `0` overlaps | `1,244` | `19,525,870,752` (`19.5259 GB` / `18.1849 GiB`) | Yes (`total_size` exact match) |
| `mtp.safetensors` | `5,664` | `5,672` (`0 mod 8`, `8 mod 16`) | Contiguous, `0` gaps, `0` overlaps | `54` | `635,795,744` (`0.6358 GB` / `0.5921 GiB`) | **No** |
| **Combined** | `154,072` | — | — | **`1,298`** | **`20,161,666,496` (`20.1617 GB` / `18.7770 GiB`)** | — |

Both files carry `__metadata__ = {"format": "pt"}`.

**Dtype Totals (`model-00001-of-00001.safetensors`)**:
- `BF16`: `994` tensors — `3,854,435,328 B` (`3.8544 GB`)
- `F32`: `154` tensors — `991,392 B` (`0.991 MB`)
- `F8_E4M3`: `48` tensors — `5,350,883,328 B` (`5.3509 GB`) (`40` NVFP4 inner scales + `8` MXFP8 weights)
- `U8`: `48` tensors — `10,319,560,704 B` (`10.3196 GB`) (`40` NVFP4 packed weights + `8` MXFP8 UE8M0 scales)

**Dtype Totals (`mtp.safetensors`)**:
- `BF16`: `54` tensors — `635,795,744 B` (`0.6358 GB`)

### 2.2 Complete Tensor Naming Pattern Table (`model-00001-of-00001.safetensors`, All `1,244` Tensors)

Every distinct `(pattern, shape, dtype)` tuple across all `1,244` tensors:

| Tensor Pattern | Count | Indices | Shape | Dtype | Total Bytes |
| :--- | ---: | :--- | :--- | :--- | ---: |
| **Embeddings & LM Head** | | | | | |
| `model.llm.embed.weight` | `1` | — | `[201024, 2304]` | `BF16` | `926,318,592` |
| `model.llm.embed_norm.weight` | `1` | — | `[2304]` | `BF16` | `4,608` |
| `model.llm.norm.weight` | `1` | — | `[2304]` | `BF16` | `4,608` |
| `model.llm.unembed.weight` | `1` | — | `[201024, 2304]` | `BF16` | `926,318,592` |
| **AttnRes & Cross-Pass Queries (`F32`)** | | | | | |
| `model.llm.attn_res.attn_queries.{i}` | `19` | `0..3, 5..9, 11..15, 17..21` | `[2304]` | `F32` | `175,104` |
| `model.llm.attn_res.attn_queries.{i}` | `4` | `4, 10, 16, 22` | `[3, 2304]` | `F32` | `110,592` |
| `model.llm.attn_res.mlp_queries.{i}` | `24` | `0..23` | `[2304]` | `F32` | `221,184` |
| `model.llm.attn_res.output_query` | `1` | — | `[2304]` | `F32` | `9,216` |
| `model.llm.middle_cycle_cross_pass_queries` | `1` | — | `[24, 2304]` | `F32` | `221,184` |
| `model.llm.middle_cycle_cross_pass_kv_queries` | `1` | — | `[24, 2304]` | `F32` | `221,184` |
| **LLM Layer Norms & Residual SConvs** | | | | | |
| `model.llm.layers.{i}.attn_norm.weight` | `20` | local (`0..4,6..10,12..16,18..22`) | `[2304]` | `BF16` | `92,160` |
| `model.llm.layers.{i}.q_input_norm.weight` | `4` | global (`5, 11, 17, 23`) | `[2304]` | `BF16` | `18,432` |
| `model.llm.layers.{i}.k_input_norm.weight` | `4` | global (`5, 11, 17, 23`) | `[2304]` | `BF16` | `18,432` |
| `model.llm.layers.{i}.v_input_norm.weight` | `4` | global (`5, 11, 17, 23`) | `[2304]` | `BF16` | `18,432` |
| `model.llm.layers.{i}.mlp_norm.weight` | `24` | `0..23` | `[2304]` | `BF16` | `110,592` |
| `model.llm.layers.{i}.attn_sconv.weight` | `24` | `0..23` | `[2304, 1, 4]` | `BF16` | `442,368` |
| `model.llm.layers.{i}.mlp_sconv.weight` | `24` | `0..23` | `[2304, 1, 4]` | `BF16` | `442,368` |
| **LLM Attention Sublayer** | | | | | |
| `model.llm.layers.{i}.attn.wq_du.weight` | `24` | `0..23` | `[3072, 2304]` | `BF16` | `339,738,624` |
| `model.llm.layers.{i}.attn.gate_attn.weight` | `24` | `0..23` | `[3072, 2304]` | `BF16` | `339,738,624` |
| `model.llm.layers.{i}.attn.wk_dv.weight` | `24` | `0..23` | `[1024, 2304]` | `BF16` | `113,246,208` |
| `model.llm.layers.{i}.attn.wv_dv.weight` | `24` | `0..23` | `[1024, 2304]` | `BF16` | `113,246,208` |
| `model.llm.layers.{i}.attn.wo_ud.weight` | `24` | `0..23` | `[2304, 3072]` | `BF16` | `339,738,624` |
| `model.llm.layers.{i}.attn.wr_du.weight` | `24` | `0..23` | `[384, 2304]` | `BF16` | `42,467,328` |
| `model.llm.layers.{i}.attn.attn_sink_proj.weight` | `24` | `0..23` | `[24, 2304]` | `BF16` | `2,654,208` |
| `model.llm.layers.{i}.attn.q_l2_clip.scale` | `24` | `0..23` | `[24, 128]` | `BF16` | `147,456` |
| `model.llm.layers.{i}.attn.rel_l2_clip.scale` | `24` | `0..23` | `[24, 16]` | `BF16` | `18,432` |
| `model.llm.layers.{i}.attn.rel_logits_proj.proj` | `24` | `0..23` | `[16, 1024]` | `BF16` | `786,432` |
| `model.llm.layers.{i}.attn.k_sconv.weight` | `20` | local (`0..4,6..10,12..16,18..22`) | `[1024, 1, 4]` | `BF16` | `163,840` |
| `model.llm.layers.{i}.attn.v_sconv.weight` | `20` | local (`0..4,6..10,12..16,18..22`) | `[1024, 1, 4]` | `BF16` | `163,840` |
| `model.llm.layers.{i}.attn.k_sconv.static_w` | `4` | global (`5, 11, 17, 23`) | `[4, 1024]` | `BF16` | `32,768` |
| `model.llm.layers.{i}.attn.k_sconv.weight_proj` | `4` | global (`5, 11, 17, 23`) | `[32, 2304]` | `BF16` | `589,824` |
| `model.llm.layers.{i}.attn.v_sconv.static_w` | `4` | global (`5, 11, 17, 23`) | `[4, 1024]` | `BF16` | `32,768` |
| `model.llm.layers.{i}.attn.v_sconv.weight_proj` | `4` | global (`5, 11, 17, 23`) | `[32, 2304]` | `BF16` | `589,824` |
| **Looped Core Pass-Gate Controllers (`L6–L17`)** | | | | | |
| `model.llm.layers.{i}.controllers.{attn,k,v,mlp}.down_weight` | `4 × 12` | `6..17` | `[64, 4608]` | `BF16` | `28,311,552` |
| `model.llm.layers.{i}.controllers.{attn,k,v,mlp}.forget_weight` | `4 × 12` | `6..17` | `[2304, 64]` | `BF16` | `14,155,776` |
| `model.llm.layers.{i}.controllers.{attn,k,v,mlp}.gain_weight` | `4 × 12` | `6..17` | `[2304, 64]` | `BF16` | `14,155,776` |
| **MoE Router (`L0–L23`)** | | | | | |
| `model.llm.layers.{i}.mlp.gate.weight` | `24` | `0..23` | `[128, 2304]` | `BF16` | `14,155,776` |
| `model.llm.layers.{i}.mlp.gate.bias` | `24` | `0..23` | `[128]` | `F32` | `12,288` |
| **MoE Experts — NVFP4 (`L0–L19`)** | | | | | |
| `model.llm.layers.{i}.mlp.experts.w13_weight` | `20` | `0..19` | `[128, 2304, 1152]` | `U8` | `6,794,772,480` |
| `model.llm.layers.{i}.mlp.experts.w13_weight_scale` | `20` | `0..19` | `[128, 2304, 144]` | `F8_E4M3` | `849,346,560` |
| `model.llm.layers.{i}.mlp.experts.w13_weight_amax` | `20` | `0..19` | `[128]` | `F32` | `10,240` |
| `model.llm.layers.{i}.mlp.experts.w13_weight_outer_scale_denominator` | `20` | `0..19` | `[1]` | `F32` | `80` |
| `model.llm.layers.{i}.mlp.experts.w2_weight` | `20` | `0..19` | `[128, 2304, 576]` | `U8` | `3,397,386,240` |
| `model.llm.layers.{i}.mlp.experts.w2_weight_scale` | `20` | `0..19` | `[128, 2304, 72]` | `F8_E4M3` | `424,673,280` |
| `model.llm.layers.{i}.mlp.experts.w2_weight_amax` | `20` | `0..19` | `[128]` | `F32` | `10,240` |
| `model.llm.layers.{i}.mlp.experts.w2_weight_outer_scale_denominator` | `20` | `0..19` | `[1]` | `F32` | `80` |
| **MoE Experts — MXFP8 (`L20–L23`)** | | | | | |
| `model.llm.layers.{i}.mlp.experts.w13_weight` | `4` | `20..23` | `[128, 2304, 2304]` | `F8_E4M3` | `2,717,908,992` |
| `model.llm.layers.{i}.mlp.experts.w13_weight_scale` | `4` | `20..23` | `[128, 2304, 72]` | `U8` | `84,934,656` |
| `model.llm.layers.{i}.mlp.experts.w2_weight` | `4` | `20..23` | `[128, 2304, 1152]` | `F8_E4M3` | `1,358,954,496` |
| `model.llm.layers.{i}.mlp.experts.w2_weight_scale` | `4` | `20..23` | `[128, 2304, 36]` | `U8` | `42,467,328` |
| **23-Layer Vision Tower & Projector (`model.visual.*`)** | | | | | |
| `model.visual.backbone.embeddings.class_embedding` | `1` | — | `[1024]` | `BF16` | `2,048` |
| `model.visual.backbone.embeddings.cls_position_embedding` | `1` | — | `[1024]` | `BF16` | `2,048` |
| `model.visual.backbone.embeddings.patch_embedding.weight` | `1` | — | `[1024, 1200]` | `BF16` | `2,457,600` |
| `model.visual.backbone.embeddings.position_embedding` | `1` | — | `[1024, 1024]` | `BF16` | `2,097,152` |
| `model.visual.backbone.ln_pre.{weight,bias}` | `2` | — | `[1024]` | `BF16` | `4,096` |
| `model.visual.backbone.layers.{i}.ln_{1,2}.{weight,bias}` | `4 × 23` | `0..22` | `[1024]` | `BF16` | `188,416` |
| `model.visual.backbone.layers.{i}.ls_{1,2}.gamma` | `2 × 23` | `0..22` | `[1024]` | `BF16` | `94,208` |
| `model.visual.backbone.layers.{i}.self_attn.{q,k,v,out}_proj.weight` | `4 × 23` | `0..22` | `[1024, 1024]` | `BF16` | `192,937,984` |
| `model.visual.backbone.layers.{i}.self_attn.{q,k,v,out}_proj.bias` | `4 × 23` | `0..22` | `[1024]` | `BF16` | `188,416` |
| `model.visual.backbone.layers.{i}.mlp.c_fc.weight` | `23` | `0..22` | `[4096, 1024]` | `BF16` | `192,937,984` |
| `model.visual.backbone.layers.{i}.mlp.c_fc.bias` | `23` | `0..22` | `[4096]` | `BF16` | `188,416` |
| `model.visual.backbone.layers.{i}.mlp.c_proj.weight` | `23` | `0..22` | `[1024, 4096]` | `BF16` | `192,937,984` |
| `model.visual.backbone.layers.{i}.mlp.c_proj.bias` | `23` | `0..22` | `[1024]` | `BF16` | `47,104` |
| `model.visual.proj_in.weight` | `1` | — | `[4096, 4096]` | `BF16` | `33,554,432` |
| `model.visual.proj_out.weight` | `1` | — | `[2304, 4096]` | `BF16` | `18,874,368` |

### 2.3 Complete Tensor Inventory (`mtp.safetensors`, All `54` Tensors, All `BF16`)

| Tensor Pattern | Count | Indices | Shape | Dtype | Per-Tensor Bytes | Total Bytes |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: |
| `fuse_weight` | `1` | — | `[4, 4]` | `BF16` | `32` | `32` |
| `mask_embed` | `1` | — | `[2304]` | `BF16` | `4,608` | `4,608` |
| `norm.weight` | `1` | — | `[2304]` | `BF16` | `4,608` | `4,608` |
| `layers.{i}.dflare_norm.weight` | `3` | `0..2` | `[2304]` | `BF16` | `4,608` | `13,824` |
| `layers.{i}.input_layernorm.weight` | `3` | `0..2` | `[2304]` | `BF16` | `4,608` | `13,824` |
| `layers.{i}.post_attention_layernorm.weight` | `3` | `0..2` | `[2304]` | `BF16` | `4,608` | `13,824` |
| `layers.{i}.self_attn.q_norm.weight` | `3` | `0..2` | `[128]` | `BF16` | `256` | `768` |
| `layers.{i}.self_attn.k_norm.weight` | `3` | `0..2` | `[128]` | `BF16` | `256` | `768` |
| `layers.{i}.self_attn.k_norm_ctx.weight` | `3` | `0..2` | `[128]` | `BF16` | `256` | `768` |
| `layers.{i}.self_attn.q_proj.weight` | `3` | `0..2` | `[3072, 2304]` | `BF16` | `14,155,776` | `42,467,328` |
| `layers.{i}.self_attn.k_proj.weight` | `3` | `0..2` | `[1024, 2304]` | `BF16` | `4,718,592` | `14,155,776` |
| `layers.{i}.self_attn.k_proj_ctx.weight` | `3` | `0..2` | `[1024, 2304]` | `BF16` | `4,718,592` | `14,155,776` |
| `layers.{i}.self_attn.v_proj.weight` | `3` | `0..2` | `[1024, 2304]` | `BF16` | `4,718,592` | `14,155,776` |
| `layers.{i}.self_attn.v_proj_ctx.weight` | `3` | `0..2` | `[1024, 2304]` | `BF16` | `4,718,592` | `14,155,776` |
| `layers.{i}.self_attn.o_proj.weight` | `3` | `0..2` | `[2304, 3072]` | `BF16` | `14,155,776` | `42,467,328` |
| `layers.{i}.mlp.gate_proj.weight` | `3` | `0..2` | `[9216, 2304]` | `BF16` | `42,467,328` | `127,401,984` |
| `layers.{i}.mlp.up_proj.weight` | `3` | `0..2` | `[9216, 2304]` | `BF16` | `42,467,328` | `127,401,984` |
| `layers.{i}.mlp.down_proj.weight` | `3` | `0..2` | `[2304, 9216]` | `BF16` | `42,467,328` | `127,401,984` |
| `markov_head.dflare_norm.weight` | `1` | — | `[2304]` | `BF16` | `4,608` | `4,608` |
| `markov_head.markov_w1.weight` | `1` | — | `[201024, 256]` | `BF16` | `102,924,288` | `102,924,288` |
| `markov_head.rnn_proj.weight` | `1` | — | `[768, 5120]` | `BF16` | `7,864,320` | `7,864,320` |
| `markov_head.rnn_proj.bias` | `1` | — | `[768]` | `BF16` | `1,536` | `1,536` |
| `markov_head.hidden_out.weight` | `1` | — | `[2304, 256]` | `BF16` | `1,179,648` | `1,179,648` |
| `markov_head.hidden_out.bias` | `1` | — | `[2304]` | `BF16` | `4,608` | `4,608` |
| **Total `mtp.safetensors`** | **`54`** | | | `BF16` | | **`635,795,744`** |

### 2.4 Quantization Layout, Packing & Verified Scale Mathematics

1. **Row/Column Orientation**:
   - All linear weights follow PyTorch `[N_out, K_in]` row-major layout (`y = x @ W^T`).
   - All MoE expert tensors follow `[E=128, N_out, K_packed]` row-major layout:
     - `w13_weight`: logical `[128, 2304, 2304]` (`N_out = 2 × 1152 = 2304`, `K_in = 2304`), fusing Gate and Up projections along dim 1.
     - `w2_weight`: logical `[128, 2304, 1152]` (`N_out = 2304`, `K_in = 1152`).
2. **NVFP4 (`L0–L19`, 20 layers, 40 weight tensors + 40 inner-scale + 40 amax + 40 outer-denom tensors)**:
   - **Packing**: Two FP4 `E2M1` values (`{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`) packed per `uint8` along the **last (`K_in`) dimension**: `w13 [128, 2304, 1152]`, `w2 [128, 2304, 576]` (low nibble `byte & 0xF` = even `k`, high nibble `byte >> 4` = odd `k`).
   - **Inner Scale**: `F8_E4M3` (`float8_e4m3fn`), 1 scale per `[1, 16]` K-block: `w13_weight_scale [128, 2304, 144]`, `w2_weight_scale [128, 2304, 72]`.
   - **Outer Scale (`amax_denominator` format)**: Per-expert FP32 `weight_amax [128]` (observed range `~0.10–0.64`) and per-tensor scalar FP32 `weight_outer_scale_denominator [1]` — verified **identically `2688.0`** ($= 448.0 \times 6.0$) across all 40 tensors in `L0–L19`.
   - **Exact Dequantization**:
     $$\text{outer\_scale}[e] = \frac{\text{weight\_amax}[e]}{2688.0}, \qquad W[e, r, k] = \operatorname{fp4\_e2m1}\!\big(W_{\text{packed}}[e, r, k]\big) \cdot \operatorname{e4m3fn}\!\big(S[e, r, \lfloor k/16 \rfloor]\big) \cdot \text{outer\_scale}[e]$$
   - **Empirical Verification**: Sampled 2,000 blocks each of `L0` `w13` and `w2`: `2,000 / 2,000` blocks achieve `max|fp4| = 6.0` (consistent with `weight_transform: "nvfp4_nearest"`), yielding dequantized row RMS `≈ 0.0208`.
   - **Reference Activation Quantization**: `required_activation_quantization` mandates per-token amax, `block_size = 16`, `nvfp4_e2m1`, `scale_dtype = float8_e4m3fn`, **`scale_selection_rule = "fouroversix_mae"`** (selecting block max 4 vs 6 by MAE per 16-element activation block).
   - **Exact Size per Expert**: `w13 (2,654,208 + 331,776 + 4)` + `w2 (1,327,104 + 165,888 + 4)` = **`4,478,984 B` (`4.4790 MB`, `4.5000 bits/weight`)**.
3. **MXFP8 (`L20–L23`, 4 layers, 8 weight tensors + 8 scale tensors)**:
   - **Weights**: `F8_E4M3` (`float8_e4m3fn`), `w13_weight [128, 2304, 2304]`, `w2_weight [128, 2304, 1152]`.
   - **Scales**: `U8` (`UE8M0` unbiased power-of-2 exponent, value $= 2^{\text{byte} - 127}$; observed bytes `113..117`, i.e. $2^{-14}..2^{-10}$), shapes `w13_weight_scale [128, 2304, 72]` and `w2_weight_scale [128, 2304, 36]`.
   - **Critical Finding on Block Shape**: Although `hf_quant_config.json` states `"weight_block_shape": [32, 32]`, direct inspection of `L20` and `L23` scale tensors proves that **every individual row has independent `[1, 32]` K-block scales** (`2,232 / 2,232` non-first rows within 32-row groups differ), and every 32-element K-block utilizes `max|fp8| ∈ [240, 448]` (exact `[224, 448]` power-of-2 MXFP8 dynamic range).
   - **Exact Dequantization**:
     $$W[e, r, k] = \operatorname{e4m3fn}\!\big(W_{\text{fp8}}[e, r, k]\big) \cdot 2^{\,\text{int}(S_{\text{u8}}[e, r, \lfloor k/32 \rfloor]) - 127}$$
   - **Reference Activation Quantization**: `mxfp8_e4m3`, `block_size = 32`, `rounding = "nearest"`, `scale_dtype = "ue8m0"`.
   - **Exact Size per Expert**: `w13 (5,308,416 + 165,888)` + `w2 (2,654,208 + 82,944)` = **`8,211,456 B` (`8.2115 MB`, `8.2500 bits/weight`)**.

### 2.5 Exact Byte & Parameter Totals by Component, Arena, and `B=1` Decode Budget

#### Component & `.ink5` Arena Breakdown (Exact Bytes)

| Arena / Component | Tensors | Exact Bytes | Decimal GB / MB | Binary GiB / MiB | Logical Parameters |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Arena 0 — LLM Dense + Control + Embed + LM Head + MTP** | | | | | |
| ProtectedFP32 (`attn_res` + `middle_cycle` + `gate.bias` + NVFP4 `amax`/`outer_denom`) | `154` | `991,392` | `0.991 MB` | `0.945 MiB` | `242,688` *(excl. amax/denom)* |
| Attention `Q/G/K/V/O` (`wq_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud`) | `120` | `1,245,708,288` | `1.2457 GB` | `1.1602 GiB` | `622,854,144` |
| Attention RelPos / Clip / Sink (`wr_du`, `rel_logits_proj`, `*_l2_clip`, `attn_sink_proj`) | `120` | `46,073,856` | `46.074 MB` | `43.939 MiB` | `23,036,928` |
| Pass-Gate Controllers (`L6–L17`, 12 physical sets × 4 sub-controllers) | `144` | `56,623,104` | `56.623 MB` | `54.000 MiB` | `28,311,552` |
| Residual SConvs (`attn_sconv`, `mlp_sconv`, 24 layers) | `48` | `884,736` | `0.885 MB` | `0.844 MiB` | `442,368` |
| KV SConvs (20 static local + 4 dynamic global) | `56` | `1,572,864` | `1.573 MB` | `1.500 MiB` | `786,432` |
| Layer Norms (`attn_norm`, `q/k/v_input_norm`, `mlp_norm`) | `56` | `258,048` | `0.258 MB` | `0.246 MiB` | `129,024` |
| MoE Router Weights (`mlp.gate.weight`, BF16) | `24` | `14,155,776` | `14.156 MB` | `13.500 MiB` | `7,077,888` |
| Embeddings (`embed.weight` + `embed_norm.weight`) | `2` | `926,323,200` | `926.323 MB` | `883.411 MiB` | `463,161,600` |
| LM Head + Final Norm (`unembed.weight` + `norm.weight`) | `2` | `926,323,200` | `926.323 MB` | `883.411 MiB` | `463,161,600` |
| `DSpark` / MTP (`mtp.safetensors`, separate file) | `54` | `635,795,744` | `635.796 MB` | `606.342 MiB` | `317,897,872` |
| **Subtotal — Arena 0 (`exact`)** | **`780`** | **`3,854,710,208`** | **`3.8547 GB`** | **`3.5900 GiB`** | **`1,927,102,096`** |
| **Arena 1 — MoE Experts (`L0–L23`)** | | | | | |
| `L0–L19` NVFP4 Weights (`U8`) | `40` | `10,192,158,720` | `10.1922 GB` | `9.4922 GiB` | `20,384,317,440` |
| `L0–L19` NVFP4 E4M3 Inner Scales (`F8_E4M3`) | `40` | `1,274,019,840` | `1.2740 GB` | `1.1865 GiB` | `0` |
| `L20–L23` MXFP8 Weights (`F8_E4M3`) | `8` | `4,076,863,488` | `4.0769 GB` | `3.7969 GiB` | `4,076,863,488` |
| `L20–L23` MXFP8 UE8M0 Scales (`U8`) | `8` | `127,401,984` | `127.402 MB` | `121.500 MiB` | `0` |
| **Subtotal — Arena 1 (`exact`, excl. 20.6 KB F32 amax/denom in Arena 0)** | **`96`** | **`15,670,444,032`** | **`15.6704 GB`** | **`14.5942 GiB`** | **`24,461,180,928`** |
| **Arena 2 — 23-Layer Vision Tower + Projector** | | | | | |
| Visual Embeddings + `ln_pre` | `6` | `4,562,944` | `4.563 MB` | `4.352 MiB` | `2,281,472` |
| 23 ViT Layers (`25,196,544 B/layer`) | `414` | `579,520,512` | `579.521 MB` | `552.674 MiB` | `289,760,256` |
| Multimodal Projector (`proj_in` + `proj_out`) | `2` | `52,428,800` | `52.429 MB` | `50.000 MiB` | `26,214,400` |
| **Subtotal — Arena 2** | **`422`** | **`636,512,256`** | **`0.6365 GB`** | **`0.5928 GiB`** | **`318,256,128`** |
| **GRAND TOTAL (`Arena 0 + 1 + 2`, Main + MTP)** | **`1,298`** | **`20,161,666,496`** | **`20.1617 GB`** | **`18.7770 GiB`** | **`26,706,539,152` (`26.71 B`)** |
| *Main Checkpoint Only (LLM + Vision, matches model card `26.4B`)* | *`1,244`* | *`19,525,870,752`* | *`19.5259 GB`* | *`18.1849 GiB`* | *`26,388,641,280` (`26.39 B`)* |
| *Optional Arena 3 (Offline Row-Wide `INT8` Prefill Mirror of `L0–L19` + FP32 row scales)* | — | *`20,431,503,360`* | *`20.4315 GB`* | *`19.0283 GiB`* | — |

**Active Parameter Count Verification**:
- 1-pass LLM layers (`L0–L23`, Top-8 experts, no controllers): `2.1832 B`; + Embed/Unembed/Norms/AttnRes (`0.9266 B`) = `3.11 B` (`3.43 B` if counting Vision Tower; model card reports `3.4B active`).
- 1 extra Core loop (`L6–L17` with controllers, Top-8 experts): `1.1199 B` (model card reports `~1.0B` per extra pass).
- 3-pass effective LLM active params (incl. embed + unembed): `5.35 B` (model card reports `5.4B`).

#### Exact `B = 1` Decode DRAM Weight Read Breakdown (48 Logical Visits, `exact` Profile)

| Component (48 Logical Visits) | Exact Bytes Read | Decimal GB | Plan Claim ([inkling2_m5max_inference_plan.md](../inkling2_m5max_inference_plan.md#L41-L48)) |
| :--- | ---: | ---: | :--- |
| NVFP4 MoE Experts (`L0–L19`, 44 visits, Top-8 + scales + amax/denom) | `1,576,602,720` | `1.5766 GB` | `1.58 GB` (matches) |
| MXFP8 Coda Experts (`L20–L23`, 4 visits, Top-8 + scales) | `262,766,592` | `0.2628 GB` | `0.26 GB` (matches) |
| Attention `Q/G/K/V/O` (`wq_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud`, 48 visits) | `2,491,416,576` | `2.4914 GB` | `1.81–2.49 GB` (at upper bound) |
| Attention RelPos / Clip / Sink (`wr_du`, `rel_logits_proj`, `*_l2_clip`, `attn_sink_proj`, 48 visits) | `92,147,712` | `0.0921 GB` | **Omitted** |
| Pass-Gate Controllers (`L6–L17`, Passes 2 & 3 = **24** visits) | `113,246,208` | `0.1132 GB` | `~170 MB` (**overcounted by 1.5×**) |
| MoE Router (48 visits, `gate.weight` + `gate.bias`) | `28,336,128` | `0.0283 GB` | `28 MB` (matches) |
| All 4 SConvs + Layer Norms + AttnRes + Embed row + Final norms | `6,403,584` | `0.0064 GB` | Grouped in `~0.21 GB` control plane |
| 201k LM Head (`unembed.weight`) | `926,318,592` | `0.9263 GB` | `0.93 GB` (matches) |
| **Total `B = 1` Decode Weight Read (`exact`)** | **`5,497,238,112`** | **`5.4972 GB` (`5.1197 GiB`)** | `~5.1–5.5 GB` |

*(Per-stage breakdown: Prelude `L0–L5` = `0.5422 GB`, Core Pass 1 `L6–L17` = `1.0843 GB`, Core Pass 2 = `1.1409 GB`, Core Pass 3 = `1.1409 GB`, Coda `L18–L23` = `0.6616 GB`, LM Head = `0.9263 GB`, AttnRes/Embed/Norms = `0.0010 GB`.)*

---

## 3. Exact Sublayer Architecture (Checkpoint-Verified)

### 3.1 Embeddings & 201k LM Head
- **Untied** (`embed` row 0 ≠ `unembed` row 0; distinct distributions: `embed` row `200057` `max_abs = 3.9375`, `unembed` row `200057` `max_abs = 0.0635`).
- `model.llm.embed.weight`: `[201024, 2304]` `BF16` (`d_model = 2304`, `vocab_size = 201024`, `unpadded_vocab_size = 200058`).
- `model.llm.embed_norm.weight`: `[2304]` `BF16` (`rms_norm_eps = 1e-6`).
- `model.llm.norm.weight`: `[2304]` `BF16` (final RMSNorm after `attn_res.output_query`).
- `model.llm.unembed.weight`: `[201024, 2304]` `BF16`, with `hf_quant_config.json` explicitly requiring **`fwd_output_dtype: "float32"`** and `config.json` specifying **`final_logit_softcapping: 30.0`** ($30 \cdot \tanh(\text{logits} / 30)$).
- **Padding Rows `200,058..201,023` (`966` rows)**: **100% non-zero** in both `embed.weight` (`max_abs = 5.28125`) and `unembed.weight` (`max_abs = 0.10449`). Sampling must mask `vocab_id >= 200,058` (`unpadded_vocab_size`), not merely `>= 201,024`.

### 3.2 Physical Layer Topology (7 Equivalence Classes Across `L0–L23` → 48 Logical Visits)

- **Prelude**: `L0–L5` (6 physical layers × 1 pass = **6 visits**, `V0..V5`).
- **Looped Core**: `L6–L17` (`core_start = 6`, `core_end = 18`, `num_passes = 3`, `is_varloop = false`) (12 physical layers × 3 passes = **36 visits**, `V6..V41`).
- **Coda**: `L18–L23` (6 physical layers × 1 pass = **6 visits**, `V42..V47`).
- **Hybrid 5:1 Attention**:
  - **20 Local (SWA) layers**: `local_layer_ids = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]`, `sliding_window_size = 1024` → **40 SWA logical visits** (`5 + 10×3 + 5 = 40`).
  - **4 Global layers**: `L5`, `L11`, `L17`, `L23` → **8 Global logical visits** (`1 + 2×3 + 1 = 8`).

Verified 100% identical tensor schemas within each of the 7 physical layer classes:

| Layer Class | Physical Layers | Tensors / Layer | Input Norms | KV SConv Type | Pass-Gate Controllers | MoE Quant |
| :--- | :--- | ---: | :--- | :--- | :---: | :--- |
| Prelude Local NVFP4 | `L0–L4` | `26` | `attn_norm`, `mlp_norm` | Static `[1024,1,4]` | No | NVFP4 |
| Prelude Global NVFP4 | `L5` | `30` | `q/k/v_input_norm`, `mlp_norm` | Dynamic (`static_w` + `weight_proj`) | No | NVFP4 |
| Core Local NVFP4 | `L6–L10, L12–L16` | `38` | `attn_norm`, `mlp_norm` | Static `[1024,1,4]` | **Yes** (`12` tensors) | NVFP4 |
| Core Global NVFP4 | `L11, L17` | `42` | `q/k/v_input_norm`, `mlp_norm` | Dynamic (`static_w` + `weight_proj`) | **Yes** (`12` tensors) | NVFP4 |
| Coda Local NVFP4 | `L18, L19` | `26` | `attn_norm`, `mlp_norm` | Static `[1024,1,4]` | No | NVFP4 |
| Coda Local MXFP8 | `L20–L22` | `22` | `attn_norm`, `mlp_norm` | Static `[1024,1,4]` | No | MXFP8 |
| Coda Global MXFP8 | `L23` | `26` | `q/k/v_input_norm`, `mlp_norm` | Dynamic (`static_w` + `weight_proj`) | No | MXFP8 |

### 3.3 Attention Sublayer, RelPos, L2-Clip, Sink, ValueNorm & All 4 `SConv(k=4)` Modules

- **Head Geometry**: `num_attention_heads = 24`, `num_key_value_heads = 8` (`G = 3`), `head_dim = 128` (`swa_head_dim = 128`, `swa_num_attention_heads = 24`, `swa_num_key_value_heads = 8`), `q_bias = false`, `o_bias = false`.
- **Linear Projections (all `BF16`, separate tensors in checkpoint)**:
  - `attn.wq_du.weight`: `[3072, 2304]` (`24 × 128`)
  - `attn.gate_attn.weight`: `[3072, 2304]` — **separate** per-element output gate tensor (not packed with Q/K/V)
  - `attn.wk_dv.weight`: `[1024, 2304]` (`8 × 128`)
  - `attn.wv_dv.weight`: `[1024, 2304]` (`8 × 128`)
  - `attn.wo_ud.weight`: `[2304, 3072]`
- **Relative Position Logits (NO RoPE in Main LLM)**:
  - `attn.wr_du.weight`: `[384, 2304]` `BF16` (`24 heads × d_rel=16`)
  - `attn.rel_l2_clip.scale`: `[24, 16]` `BF16` (`rel_l2_clip_threshold = 8.0`)
  - `attn.rel_logits_proj.proj`: `[16, 1024]` `BF16` (`d_rel = 16`, `rel_extent = 1024`; shared across the 24 heads)
- **Q L2-Clip & Long-Context Log Scaling**:
  - `attn.q_l2_clip.scale`: `[24, 128]` `BF16` (`qk_l2_clip_threshold = 22.627416997969522` $= 16\sqrt{2}$; note no separate `k_l2_clip.scale` parameter tensor exists)
  - `log_scaling_n_floor = 8192`, `log_scaling_alpha = 0.1`
- **Input-Dependent Attention Sink**:
  - `attn.attn_sink_proj.weight`: `[24, 2304]` `BF16` — linear projection from `d_model = 2304` to `24` per-head sink logits per token (not static scalar weights).
- **Gamma-Free ValueNorm**:
  - `use_value_norm_no_gamma = true` — confirmed zero ValueNorm weight tensors in the checkpoint.
- **All Four `SConv(k=4)` Modules per Layer (`sconv_kernel_size = 4`)**:
  1. `layers.{i}.attn_sconv.weight`: `[2304, 1, 4]` `BF16` on all 24 layers (observed `L0` tap abs-mean `[0.074, 0.129, 0.433, 0.806]` → tap 3 = current token $t$).
  2. `layers.{i}.mlp_sconv.weight`: `[2304, 1, 4]` `BF16` on all 24 layers (observed `L0` tap abs-mean `[0.028, 0.038, 0.096, 0.438]` → tap 3 = current token $t$).
  3. `layers.{i}.attn.k_sconv`:
     - **20 Local layers**: static `k_sconv.weight [1024, 1, 4]` `BF16` (observed `L0` tap abs-mean `[0.133, 0.222, 0.596, 0.786]` → tap 3 = current token $t$).
     - **4 Global layers (`5, 11, 17, 23`)**: dynamic `k_sconv.static_w [4, 1024]` `BF16` + `k_sconv.weight_proj [32, 2304]` `BF16` (`32 = 8 KV heads × 4 taps`; observed `L5` `static_w` tap abs-mean `[1.573, 1.867, 0.736, 0.485]` → lag-indexed peak at taps 0–1, opposite of `[C,1,4]`!).
  4. `layers.{i}.attn.v_sconv`:
     - **20 Local layers**: static `v_sconv.weight [1024, 1, 4]` `BF16` (observed `L0` tap abs-mean `[0.094, 0.157, 0.259, 1.931]` → tap 3 = current token $t$).
     - **4 Global layers (`5, 11, 17, 23`)**: dynamic `v_sconv.static_w [4, 1024]` `BF16` + `v_sconv.weight_proj [32, 2304]` `BF16` (observed `L5` `static_w` tap abs-mean `[1.346, 1.123, 0.607, 0.382]` → lag-indexed!).
  - **Per-Physical-Layer Weights vs. Per-Logical-Visit State Caches**:
    - **Weights**: `24` physical sets (Core `L6–L17` weights shared across all 3 passes).
    - **Runtime State Caches**: **`48` logical visits × `4` SConvs = `192` conv-state buffers per sequence** (`3` history slots × `6,656` channels/visit = `2304 + 2304 + 1024 + 1024`).
    - **Exact BF16 Conv-State Size**: `48 × 6,656 × 3 × 2 B` = **`1,916,928 B` = `1,872 KiB` (`1.828 MiB`) per sequence** (plan estimated `576 KiB`, which counted only `k_sconv + v_sconv = 2,048` channels).

### 3.4 AttnRes & Cross-Pass Controller

- **Within-Pass Block AttnRes** (`n_layers_per_attn_res_block = 6`, `attn_res_normalize_values = true`, all `F32`):
  - `model.llm.attn_res.attn_queries.{0..22}` (**23 tensors**, indexed `layer - 1` for `L1..L23`; `L0` attn has only the initial embedding block):
    - Indices **`4, 10, 16, 22`** (Global `L5, L11, L17, L23`): shape **`[3, 2304]`** `F32` (3 separate AttnRes readouts for `Q`, `K`, `V` inputs, paired with `q_input_norm`, `k_input_norm`, `v_input_norm`).
    - All other 19 indices (`0..3, 5..9, 11..15, 17..21`): shape **`[2304]`** `F32` (single readout paired with `attn_norm`).
  - `model.llm.attn_res.mlp_queries.{0..23}` (**24 tensors**, shape `[2304]` `F32`).
  - `model.llm.attn_res.output_query`: `[2304]` `F32` (final readout before `model.llm.norm`).
- **Cross-Pass AttnRes Queries (`F32`)**:
  - `model.llm.middle_cycle_cross_pass_queries`: `[24, 2304]` `F32` (24 rows = 12 core layers × 2 sublayers: `attn/Q` + `mlp`, shared across Passes 2 & 3).
  - `model.llm.middle_cycle_cross_pass_kv_queries`: `[24, 2304]` `F32` (24 rows = 12 core layers × 2 KV streams: `K` + `V`, shared across Passes 2 & 3).
- **Rank-64 Pass-Gate Controllers (`L6–L17` ONLY, `BF16`, shared across Passes 2 & 3)**:
  - Four sub-controllers per core layer: `controllers.{attn, k, v, mlp}`:
    - `down_weight`: `[64, 4608]` `BF16` (`4608 = 2 × 2304`)
    - `forget_weight`: `[2304, 64]` `BF16`
    - `gain_weight`: `[2304, 64]` `BF16`
  - **Count**: `12` physical layers × `4` sub-controllers × `3` tensors = `144` tensors = **`56,623,104 B` (`56.62 MB`) stored**; executed on Passes 2 & 3 (**24** visits) = **`113.25 MB`** total DRAM traffic per token.

### 3.5 MoE Router & Experts

- **Router (`L0–L23`)**:
  - `layers.{i}.mlp.gate.weight`: `[128, 2304]` `BF16`
  - `layers.{i}.mlp.gate.bias`: `[128]` `F32` (`use_gate_bias = true`)
  - Hyperparameters: `n_routed_experts = 128`, `num_experts_per_tok = 8`, `n_shared_experts = 0`, `route_scale = 8.0`.
- **Experts (`L0–L23`, SwiGLU, `intermediate_size = 1152`)**:
  - Packed `w13_weight` (Gate + Up fused along dim 1, logical `[128, 2304, 2304]`) and `w2_weight` (Down, logical `[128, 2304, 1152]`).
  - `L0–L19`: **NVFP4** (`U8` weights, `F8_E4M3` `[1, 16]` scales, `F32` per-expert `amax` + scalar `outer_scale_denominator = 2688.0`).
  - `L20–L23`: **MXFP8** (`F8_E4M3` weights, `U8` `UE8M0` `[1, 32]` per-row scales).
  - **Mandatory SwiGLU Softcaps**: **`mlp_gate_softcap = 4.0`**, **`mlp_up_softcap = 25.0`**.

### 3.6 `DSpark` / MTP Draft Model (`mtp.safetensors`)

- **Location**: Separate file [mtp.safetensors](../model/mtp.safetensors) (`635,801,416 B` on disk, `635,795,744 B` tensor payload, `54` `BF16` tensors; not in `model.safetensors.index.json`, documented under `"mtp"` in `hf_quant_config.json` and `"mtp_config"` in `config.json`).
- **Config**: `num_hidden_layers = 3`, `hidden_size = 2304`, `intermediate_size = 9216` (dense SwiGLU), `num_attention_heads = 24`, `num_key_value_heads = 8`, `head_dim = 128`, `rms_norm_eps = 1e-6`, `q_bias = false`, `o_bias = false`, **`rope_theta = 1000000.0`**, **`local_layer_ids = [0, 2]`**, `sliding_window_size = 1024`, **`block_size = 8`**, **`target_layer_ids = [5, 23, 41, 48]`**, **`markov_rank = 256`**, **`markov_head_type = "rnn_hidden"`**.
- **Tap Fusion**: `fuse_weight [4, 4]` `BF16` (`32 B` — mixes the 4 target taps `[5, 23, 41, 48]` into 4 target-feature streams normalized by `layers.{0,1,2}.dflare_norm.weight` and `markov_head.dflare_norm.weight`). Observed values:
  ```
  row 0: [-0.20117,  0.00011,  1.80469, -0.06250]
  row 1: [ 0.68750,  0.29492,  0.74219, -0.50391]
  row 2: [-0.03125, -1.14062,  0.43555,  0.92969]
  row 3: [ 0.86328, -1.73438,  2.17188, -0.89062]
  ```
- **Draft Layers (`layers.0..2`, `174.60 MB/layer` = `523.81 MB` BF16 total)**:
  - Each layer has self-attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm [128]`, `k_norm [128]`) **plus** DFlare cross-context projections (`k_proj_ctx [1024, 2304]`, `v_proj_ctx [1024, 2304]`, `k_norm_ctx [128]`, `dflare_norm [2304]`), plus `input_layernorm`, `post_attention_layernorm`, and dense SwiGLU (`gate_proj`, `up_proj`, `down_proj` with `d_ff = 9216`).
- **Block Mask & Output Head (`111.99 MB` BF16)**:
  - `mask_embed [2304]`, `norm.weight [2304]`.
  - `markov_head`: `dflare_norm [2304]`, **`markov_w1.weight [201024, 256]` (`102.92 MB`, rows `200058..201023` non-zero up to `1.3906`)**, `rnn_proj.weight [768, 5120]` + `bias [768]` (`768 = 3 × 256`; `5120 = 2304 + 2304 + 256 + 256`), `hidden_out.weight [2304, 256]` + `bias [2304]`.
  - **No separate 201k LM head** in `mtp.safetensors`; reuses `model.llm.unembed.weight [201024, 2304]`.

### 3.7 23-Layer Vision Tower & Projector (`model.visual.*`)

- **Total Size**: `422` `BF16` tensors, **`636,512,256 B` (`636.51 MB` / `607.03 MiB`)**, `318.26M` params.
- **Embeddings & Pre-LN** (`4.56 MB`):
  - `patch_embedding.weight`: `[1024, 1200]` `BF16` (linear projection of `3 × 20 × 20 = 1200` RGB pixels per `native_patch_size = 20` patch, no bias; note `temporal_patch_size = 2` is in `vision_config` but `patch_embedding` input dim is `1200`, not `2400`).
  - `class_embedding [1024]`, `cls_position_embedding [1024]`, `position_embedding [1024, 1024]` (`32 × 32 = 1024` spatial grid for `posemb_grid_size = 32`), `ln_pre.{weight,bias} [1024]`.
- **23 Transformer Layers** (`layers.0..22`, `25.20 MB/layer` = `579.52 MB`):
  - `hidden_size = 1024`, `num_attention_heads = 16` (`head_dim = 64`), `mlp_ratio = 4.0` (`4096`), `layer_norm_eps = 1e-5`.
  - Pre-LN (`ln_1`, `ln_2` with bias), **LayerScale (`ls_1.gamma [1024]`, `ls_2.gamma [1024]`)**, separate `q/k/v/out_proj` (all with bias), MLP `c_fc`/`c_proj` (with bias).
- **Spatial Merger & Projector** (`52.43 MB`):
  - `adapter_merge_size = 2` merges `2×2` patches (`4 × 1024 = 4096`), followed by bias-free MLP (`projector_bias = false`): `proj_in.weight [4096, 4096]` → `proj_out.weight [2304, 4096]`.

---

## 4. Tokenizer Format & Complete Special Token Table

- **Dual Identical Distribution**:
  - [tokenizer.json](../model/tokenizer.json): HuggingFace `PreTrainedTokenizerFast` BPE (`version: "1.0"`, `normalizer: null`, `Split` with `o200k_base`-style Unicode regex + `ByteLevel` pre-tokenizer/post-processor/decoder).
  - [tiktoken/tokenizer.model](../model/tiktoken/tokenizer.model): `200,058` base64-encoded token lines (IDs `0..200,057`).
  - **Verified Byte-for-Byte Equivalence**: `0` mismatches across all `199,998` base BPE tokens (`0..199,997`) and all `60` added special tokens (`199,998..200,057`).
- **Exact Vocabulary Partition (`vocab_size = 201,024`)**:
  - **`0 .. 199,997`** (`199,998` tokens): Base ByteLevel BPE vocabulary (`424,413` merges).
  - **`199,998 .. 200,057`** (**`60` tokens**): Added special/control/tool/unused tokens (all `special = true`).
  - **`200,058 .. 201,023`** (**`966` IDs**): **Unmapped padding slots** (`vocab_size - unpadded_vocab_size = 201,024 - 200,058 = 966`; `201,024 = 64 × 3,141`). Not present in `tokenizer.json` or `tiktoken/tokenizer.model`.

### Complete Table of All `60` Added Special Tokens (`199,998 .. 200,057`)

| Token ID | Content | Role / Usage |
| ---: | :--- | :--- |
| `199998` | `<|unused|>` | Reserved special slot |
| `199999` | `<|endoftext|>` | **`pad_token_id`** (`generation_config.json`, `tokenizer_config.json`) |
| `200000` | `<|message_user|>` | User message header |
| `200001` | `<|message_model|>` | Assistant message header |
| `200002` | `<|message_system|>` | System message header |
| `200003` | `<|message_tool|>` | Tool-response message header |
| `200004` | `<|content_text|>` | Text content channel |
| `200005` | `<|content_image|>` | Image content channel |
| `200006` | `<|content_model_end_sampling|>` | **`eos_token_id`** (primary generation stop token) |
| `200007` | `<|unused_200007|>` | Reserved special slot |
| `200008` | `<|content_thinking|>` | Reasoning/thinking channel start |
| `200009` | `<|unused_200009|>` | Reserved special slot |
| `200010` | `<|end_message|>` | Message/block terminator (`response_template` close & anchor) |
| `200011..200021` | `<|unused_200011|>` .. `<|unused_200021|>` | 11 reserved special slots |
| `200022` | `<|content_tool_error|>` | Tool error channel |
| `200023` | `<|unused_200023|>` | Reserved special slot |
| `200024` | `<|content_xml|>` | Tool declaration channel (`tool_declare<|content_xml|>...`) |
| `200025..200027` | `<|unused_200025|>` .. `<|unused_200027|>` | 3 reserved special slots |
| `200028` | `<|begin_of_text|>` | BOS-named token (not set as `bos_token`; omitted by `chat_template.jinja`) |
| `200029..200048` | `<|unused_200029|>` .. `<|unused_200048|>` | 20 reserved special slots |
| `200049` | `<|content_invoke_tool_json|>` | Structured JSON tool-call channel |
| `200050..200053` | `<|unused_200050|>` .. `<|unused_200053|>` | 4 reserved special slots |
| **`200054`** | **`<|unused_200054|>`** | **ACTIVE `image_token` placeholder** (`processor_config.json` & `chat_template.jinja`) |
| `200055..200056` | `<|unused_200055|>` .. `<|unused_200056|>` | 2 reserved special slots |
| `200057` | `<|content_invoke_tool_text|>` | Text tool-call channel |

---

## 5. Actionable Corrections Required for Engine & Reference Implementation

1. **Tokenizer & Head Masking**: Pin **`199,998..200,057`** (60 special/tool/image tokens) in any Top-32k draft head — NOT `200,058..201,023`. Mask output logits for **`vocab_id >= 200,058`** (`unpadded_vocab_size`) to `-inf` (in addition to any hardware alignment padding `201,024..201,087`), because checkpoint rows `200,058..201,023` are non-zero.
2. **Exact Forward-Pass Operators**: Implement all omitted checkpoint primitives in both `ref/` and Metal kernels:
   - `embed_norm` (`[2304]`), `final_logit_softcapping = 30.0`, `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`, `unembed` FP32 output.
   - Global layers (`L5, L11, L17, L23`) 3-input AttnRes (`attn_queries.{4,10,16,22} [3, 2304]`) + `q/k/v_input_norm` **in all passes (including Pass 1 / Prelude / Coda)** + dynamic `k_sconv`/`v_sconv` (`static_w [4,1024]` + `weight_proj [32,2304]`).
   - All **4** `SConv(k=4)` modules per layer (`attn_sconv`, `mlp_sconv`, `k_sconv`, `v_sconv`) with **`48 × 4 = 192` per-visit states (`1,872 KiB` BF16/seq)**, verifying `[C,1,4]` vs `[4,1024]` tap order.
   - `wr_du`, `rel_l2_clip.scale` (`8.0`), `rel_logits_proj.proj [16, 1024]`, `q_l2_clip.scale` ($16\sqrt{2}$), `log_scaling` (`n_floor=8192, alpha=0.1`), and input-dependent `attn_sink_proj [24, 2304]`.
3. **Quantization Parity**: Use `outer_scale = amax / 2688.0` for `L0–L19` NVFP4 (`fouroversix_mae` for reference W4A4 activations), and use per-row `[1, 32]` UE8M0 scales for `L20–L23` MXFP8 (ignoring the stale `[32, 32]` string in `hf_quant_config.json`).
4. **DSpark / MTP Loader & Kernel Design**: Load `mtp.safetensors` separately (not from `model.safetensors.index.json`); redesign Pillar 3 around the real DFlare + Markov RNN (`fuse_weight [4,4]`, `k/v_proj_ctx`, `q/k/k_ctx` norms, RoPE `1e6`, SWA `[0,2]`, `mask_embed`, `block_size = 8`, `markov_head` with `markov_w1 [201024, 256]`).
5. **Memory Budgets**: Update Arena 1 (`15.67 GB`), Arena 2 (`0.637 GB`), Pass-Gate storage (`56.62 MB`, `113.25 MB` traffic across 24 visits), SConv state (`1.83 MiB/seq`, `29.25 MiB` for 16 agents), and `B = 1` exact decode read (`5.497 GB` including `92.15 MB` of `wr_du`/relpos/sink).
