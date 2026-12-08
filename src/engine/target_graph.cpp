#include "octoling/target_graph.hpp"
#include "octoling/ink5_gpu_defs.h"
#include "octoling/lora_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>

namespace octoling {

const char* profile_stage_name(ProfileStage stage) noexcept {
    switch (stage) {
        case ProfileStage::Embed:            return "Embed";
        case ProfileStage::AttnRes:          return "AttnRes";
        case ProfileStage::PassGateAttn:     return "PassGateAttn";
        case ProfileStage::Qkvg:             return "Qkvg";
        case ProfileStage::RelPosSink:       return "RelPosSink";
        case ProfileStage::SConvKvStore:     return "SConvKvStore";
        case ProfileStage::AttnSwa:          return "AttnSwa";
        case ProfileStage::AttnGlobal:       return "AttnGlobal";
        case ProfileStage::AttnStage2:       return "AttnStage2";
        case ProfileStage::WoProj:           return "WoProj";
        case ProfileStage::SConvAttn:        return "SConvAttn";
        case ProfileStage::ResidualAttn:     return "ResidualAttn";
        case ProfileStage::PassGateMlp:      return "PassGateMlp";
        case ProfileStage::RouterTop8:       return "RouterTop8";
        case ProfileStage::MoeBuildPlan:     return "MoeBuildPlan";
        case ProfileStage::MoeC2aNvfp4:      return "MoeC2aNvfp4";
        case ProfileStage::MoeC2aLast4:      return "MoeC2aLast4";
        case ProfileStage::MoeC2bNvfp4:      return "MoeC2bNvfp4";
        case ProfileStage::MoeC2bLast4:      return "MoeC2bLast4";
        case ProfileStage::MoeCold:          return "MoeCold";
        case ProfileStage::MoeMedium:        return "MoeMedium";
        case ProfileStage::MoeHotNvfp4:      return "MoeHotNvfp4";
        case ProfileStage::MoeHotLast4:      return "MoeHotLast4";
        case ProfileStage::MoeSerialCombine: return "MoeSerialCombine";
        case ProfileStage::SConvMlp:         return "SConvMlp";
        case ProfileStage::ResidualMlp:      return "ResidualMlp";
        case ProfileStage::FinalNorm:        return "FinalNorm";
        case ProfileStage::LmHead:           return "LmHead";
        case ProfileStage::Count:            break;
    }
    return "Unknown";
}

namespace {

constexpr double kM5MaxDramBandwidthGBs = 614.0;
constexpr double kM5MaxFp16Tflops = 70.0;
constexpr double kM5MaxInt8Tops = 120.0;

// Exact B=1 48-visit decode DRAM traffic (verified in docs/model_ground_truth.md & docs/ink5_spec.md)
constexpr uint64_t kDecodeExactBytesPerToken = 5497200000ull;     // 5.4972 GB
constexpr uint64_t kDecodeTurboSafeBytesPerToken = 3841900000ull; // 3.8419 GB

} // namespace

// -----------------------------------------------------------------------------
// ScratchpadLayout::compute (Enforces Hard <= 350 MiB Pillar 4 Ceiling)
// -----------------------------------------------------------------------------
Result<ScratchpadLayout> ScratchpadLayout::compute(
    uint32_t max_chunk_tokens,
    uint32_t max_logit_rows,
    uint32_t max_loop_passes)
{
    if (max_chunk_tokens == 0 || max_logit_rows == 0 || max_loop_passes == 0 || max_loop_passes > 10) {
        return make_error(ErrorCode::InvalidArgument,
                          "Invalid ScratchpadLayout dimensions (passes must be in [1..10])");
    }

    ScratchpadLayout L;
    L.max_chunk_tokens = max_chunk_tokens;
    L.max_logit_rows = std::min(max_logit_rows, max_chunk_tokens);
    L.max_loop_passes = max_loop_passes;
    // Fixed 8 slots for all N in [1..10]: active block_states reset to Prelude across Core passes,
    // and inkling_safe.metal uses slot 4 (L23 mirror) and slot 7 (Local Core P2/P3 pre-gate tmp).
    L.max_attn_res_blocks = 8u;

    const size_t M = max_chunk_tokens;
    const size_t B_log = L.max_logit_rows;
    const size_t splitk_rows = std::min<size_t>(M, 16ull); // Split-K attention runs for non-cascade M <= 16
    const size_t total_visits = ModelConfig::total_visits(max_loop_passes);

    auto al = [](size_t bytes) noexcept -> size_t {
        return align_up(bytes, kCachelineSize);
    };
    const size_t f32_d  = al(M * ModelConfig::d_model * sizeof(float));
    const size_t bf16_d = al(M * ModelConfig::d_model * sizeof(uint16_t));

    // Persistent Residual + DSpark Taps
    L.off_hidden_a    = 0;
    L.off_dspark_taps = f32_d; // [4, M, 2304] BF16 (overflow-free for M > B_log)
    const size_t z1   = L.off_dspark_taps + al(4ull * M * ModelConfig::d_model * sizeof(uint16_t));

    // Zone 1 (z1): MoE h_ff [M, 8, 1152] BF16 (= 2*f32_d) aliased with lifetime-disjoint:
    //   - x_q/x_k/x_v [3, M, 2304] BF16 (live PG_Norm..SConvKvStore when h_ff is dead)
    //   - moe_expert_out (va_sublayer_out [M, 2304] FP32) at z1 + f32_d for M >= 16 (2*8 <= 16 guarantees
    //     C2b decode M <= 8 never overlaps h_ff; parallel SConv stashes run-end tail per-tok in blocks[5/7]
    //     so va_sublayer_out is dead before ResidualAddCommitMlp fused Pre-Attn even at M == C!)
    L.off_moe_h_ff       = z1;
    L.off_x_q            = z1;
    L.off_x_k            = L.off_x_q + bf16_d;
    L.off_x_v            = L.off_x_k + bf16_d;
    L.off_moe_expert_out = (M >= 16ull) ? (z1 + f32_d) : (z1 + al(M * ModelConfig::top_k * ModelConfig::d_ff * sizeof(uint16_t)));
    const size_t z1_end  = std::max({
        z1 + al(M * ModelConfig::top_k * ModelConfig::d_ff * sizeof(uint16_t)),
        L.off_x_v + bf16_d,
        L.off_moe_expert_out + f32_d,
    });

    // Zone 2 (off_attn_res_blocks = z1_end):
    //   - Slots 0..3 (4*f32_d): persistent AttnRes blocks across visits
    //   - z2 = off_attn_res_blocks + 4*f32_d: transient Slots 4..7 (PassGate cat_ptr(2) @ slot 4, x_ptr(0..2) @ slots 5..7)
    //     aliased with lifetime-disjoint moe_slot_buf [M, 8, 2304] BF16, hidden_b (FinalNorm post-V47), and act_int8
    L.off_attn_res_blocks = z1_end;
    const size_t z2       = L.off_attn_res_blocks + 4ull * f32_d;
    L.off_hidden_b        = z2;
    L.off_moe_slot_buf    = z2;
    L.off_act_int8        = z2;
    const size_t z3       = z2 + std::max<size_t>(size_t(4) * f32_d, al(M * ModelConfig::top_k * ModelConfig::d_model * sizeof(uint16_t)));

    // Zone 3 (z3): PassGate m_ptr(0..2) + h_ptr(0..2) (via va_q_buf) aliased with lifetime-disjoint:
    //   - Family A/B Attention buffers (q, gate, attn_out, wr, sink, k, v, splitk_partial)
    //   - Family C MoE input x_mlp (written by PG_Norm after PG_Up finishes reading m_ptr(0))
    //   - Post-V47 FP32 logits [B_log, 201088] (disjoint from hidden_b @ z2, dspark_taps, and sconv_trace @ z2+768 KiB)
    const size_t pg_end   = z3 + size_t(3) * f32_d + al(size_t(3) * M * size_t(INK5_GATE_RANK) * sizeof(float));
    L.off_q               = z3;
    L.off_gate_attn       = L.off_q + al(M * ModelConfig::q_dim * sizeof(uint16_t));
    L.off_attn_out        = L.off_gate_attn + al(M * ModelConfig::q_dim * sizeof(uint16_t));
    L.off_wr              = L.off_attn_out + al(M * ModelConfig::q_dim * sizeof(uint16_t));
    L.off_sink            = L.off_wr + al(M * (ModelConfig::n_heads * ModelConfig::d_rel) * sizeof(float));
    const size_t after_m0 = std::max(L.off_sink + al(M * ModelConfig::n_heads * sizeof(float)), z3 + f32_d);
    L.off_k               = after_m0;
    L.off_v               = L.off_k + al(M * ModelConfig::kv_dim * sizeof(uint16_t));
    L.off_splitk_partial  = L.off_v + al(M * ModelConfig::kv_dim * sizeof(uint16_t));
    L.off_splitk_lse      = L.off_splitk_partial;
    const size_t attn_end = L.off_splitk_partial + al(splitk_rows * 40ull * ModelConfig::n_heads * 130ull * sizeof(float));
    L.off_x_mlp           = z3;
    L.off_logits_fp32     = z3;
    size_t cur            = std::max({
        pg_end,
        attn_end,
        L.off_x_mlp + bf16_d,
        L.off_logits_fp32 + al(B_log * ModelConfig::padded_vocab_size * sizeof(float)),
    });

    // Sequential Tail (persistent / small metadata + prior-pass + prelude snapshot)
    auto alloc = [&](size_t bytes) -> size_t {
        const size_t off = align_up(cur, kCachelineSize);
        cur = align_up(off + bytes, kCachelineSize);
        return off;
    };
    L.off_router_logits    = alloc(std::max<size_t>(M, 2ull) * ModelConfig::n_experts * sizeof(float));
    L.off_topk_indices     = alloc(M * ModelConfig::top_k * sizeof(uint32_t));
    L.off_topk_weights     = alloc(M * ModelConfig::top_k * sizeof(float));
    // MoePlanHeader (128 B @ +0) + counts (512 B @ +128) + offsets (640 B @ +640)
    // + bucket_expert_ids (512 B @ +1280) + sorted_slots (M*8*4 B @ +1792)
    const size_t moe_plan_bytes = 1792ull + M * ModelConfig::top_k * sizeof(uint32_t);
    L.off_moe_plan         = alloc(moe_plan_bytes);
    L.off_act_int8_scales  = alloc(M * sizeof(float));
    const size_t meta_bytes = sizeof(KvPageMeta) + 1024ull + (M * 6ull + B_log) * sizeof(uint32_t);
    L.off_token_meta       = alloc(meta_bytes);
    L.off_visit_args       = alloc(total_visits * sizeof(Ink5VisitArgs));
    L.off_prev_pass_blocks = alloc(2ull * M * ModelConfig::d_model * sizeof(float));
    L.off_prelude_hidden   = alloc(M * ModelConfig::d_model * sizeof(float));

    L.total_bytes = align_up(cur, kPageSize);
    if (L.total_bytes > kMaxScratchpadBytes) {
        return make_error(
            ErrorCode::OutOfMemory,
            "Static scratchpad size (" + std::to_string(L.total_bytes / (1024 * 1024)) +
                " MiB) exceeds hard Pillar 4 ceiling of 350 MiB (reduce max_chunk_tokens or max_logit_rows)");
    }
    return L;
}

// -----------------------------------------------------------------------------
// Logical Visit Schedule Builder (N in [1..10], DSpark Strictly Locked to N==3)
// -----------------------------------------------------------------------------
Result<std::vector<VisitScheduleEntry>> build_visit_schedule(
    uint32_t num_passes,
    uint32_t mtp_tap_index_mode)
{
    if (num_passes < 1 || num_passes > 10) {
        return make_error(ErrorCode::InvalidArgument,
                          "num_passes must be in [1..10] (got " + std::to_string(num_passes) + ")");
    }
    if (mtp_tap_index_mode > 2) {
        return make_error(ErrorCode::InvalidArgument, "mtp_tap_index_mode must be 0, 1, or 2");
    }

    const uint32_t total = ModelConfig::total_visits(num_passes);
    std::vector<VisitScheduleEntry> sched;
    sched.reserve(total);

    uint32_t swa_cursor = 0;
    uint32_t glob_cursor = 0;

    for (uint32_t v = 0; v < total; ++v) {
        VisitScheduleEntry e{};
        e.visit_idx = v;
        e.physical_layer_id = ModelConfig::visit_to_physical_layer(v, num_passes);
        e.pass_idx = ModelConfig::visit_to_pass_index(v, num_passes);
        if (v < ModelConfig::core_start) {
            e.stage = VisitStage::Prelude;
        } else if (v < ModelConfig::core_start + (ModelConfig::core_end - ModelConfig::core_start) * num_passes) {
            e.stage = VisitStage::Core;
        } else {
            e.stage = VisitStage::Coda;
        }

        e.is_global = ModelConfig::is_global_layer(e.physical_layer_id);
        e.is_3_input = e.is_global || (e.pass_idx > 0);
        e.has_controllers = (e.stage == VisitStage::Core) && (e.pass_idx > 0);
        e.is_dynamic_kv_sconv = e.is_global;
        e.kv_cache_idx = e.is_global ? glob_cursor++ : swa_cursor++;
        e.sconv_state_idx = v;
        e.attn_res_block_idx = v / ModelConfig::n_layers_per_attn_res_block;
        e.is_attn_res_block_end = (v % ModelConfig::n_layers_per_attn_res_block) ==
                                  (ModelConfig::n_layers_per_attn_res_block - 1);
        e.attn_res_query_idx = (e.physical_layer_id == 0) ? -1 : static_cast<int32_t>(e.physical_layer_id - 1);
        e.cross_pass_query_row = e.has_controllers ? (2u * (e.physical_layer_id - ModelConfig::core_start)) : ~0u;
        e.is_nvfp4_experts = (e.physical_layer_id < ModelConfig::nvfp4_layer_end);

        // Hard Pillar 3 Invariant: DSpark taps ONLY active when N == 3!
        // Aligned with Ink5PackOptions / Ink5Loader (#50/#53):
        //   mode 1 (default, verified SGLang KL=0.0009): post-{V4,V22,V40} -> slots {0,1,2} + FinalNormAndTap -> slot 3
        //   mode 0 (legacy post-visit):                  post-{V5,V23,V41} -> slots {0,1,2} + FinalNormAndTap -> slot 3
        //   mode 2 (legacy all-4 in-visit):              post-{V4,V22,V40,V47} -> slots {0,1,2,3}
        e.dspark_tap_slot = -1;
        if (num_passes == ModelConfig::default_loop_passes) {
            if (mtp_tap_index_mode == 1) {
                if (v == 4) e.dspark_tap_slot = 0;
                else if (v == 22) e.dspark_tap_slot = 1;
                else if (v == 40) e.dspark_tap_slot = 2;
            } else if (mtp_tap_index_mode == 0) {
                if (v == 5) e.dspark_tap_slot = 0;
                else if (v == 23) e.dspark_tap_slot = 1;
                else if (v == 41) e.dspark_tap_slot = 2;
            } else {
                if (v == 4) e.dspark_tap_slot = 0;
                else if (v == 22) e.dspark_tap_slot = 1;
                else if (v == 40) e.dspark_tap_slot = 2;
                else if (v == 47) e.dspark_tap_slot = 3;
            }
        }

        sched.push_back(e);
    }

    return sched;
}

// -----------------------------------------------------------------------------
// TargetGraph::plan_step (Pure-CPU Deterministic Planner & Validator)
// -----------------------------------------------------------------------------
namespace {

bool can_fuse_sconv_residual(const TargetBatchInput& input) noexcept {
    const size_t M = input.token_ids.size();
    // Fuse single-tok SConvAttn/Mlp for batched decode (M >= 2, e.g. B=16 -> -96 dispatches/barriers);
    // keep B=1 (M == 1) on parallel 36-core {36, 1, 1} SConvAttn/Mlp to avoid 1-TG single-core BW cap.
    if (M < 2 || M != input.sequences.size() || input.token_seq_indices.size() != M) {
        return false;
    }
    for (size_t i = 0; i < M; ++i) {
        if (input.sequences[i].num_new_tokens != 1u) return false;
        const uint32_t sidx = input.token_seq_indices[i];
        if (sidx >= M) return false;
        const uint32_t sid_i = (input.va_kv_meta != 0) ? input.sequences[sidx].seq_id : sidx;
        for (size_t j = 0; j < i; ++j) {
            const uint32_t sidx_j = input.token_seq_indices[j];
            const uint32_t sid_j  = (input.va_kv_meta != 0) ? input.sequences[sidx_j].seq_id : sidx_j;
            if (sid_i == sid_j) return false;
        }
    }
    return true;
}

} // namespace

Result<TargetDispatchPlan> TargetGraph::plan_step(
    const TargetGraphConfig& cfg,
    const TargetBatchInput& input)
{
    const uint32_t M = static_cast<uint32_t>(input.token_ids.size());
    if (M == 0) {
        return make_error(ErrorCode::InvalidArgument, "TargetBatchInput::token_ids must be non-empty");
    }
    if (M > cfg.max_chunk_tokens) {
        return make_error(ErrorCode::InvalidArgument,
                          "Batch token count M=" + std::to_string(M) +
                              " exceeds configured max_chunk_tokens=" + std::to_string(cfg.max_chunk_tokens));
    }
    if (input.token_positions.size() != M || input.token_seq_indices.size() != M) {
        return make_error(ErrorCode::InvalidArgument,
                          "token_positions and token_seq_indices must match token_ids.size()");
    }
    if (input.sequences.empty()) {
        return make_error(ErrorCode::InvalidArgument, "TargetBatchInput::sequences must be non-empty");
    }
    if (input.sequences.size() > cfg.max_chunk_tokens) {
        return make_error(ErrorCode::InvalidArgument,
                          "TargetBatchInput::sequences exceeds configured max_chunk_tokens");
    }
    for (uint32_t sidx : input.token_seq_indices) {
        if (sidx >= input.sequences.size()) {
            return make_error(ErrorCode::InvalidArgument,
                              "token_seq_indices contains out-of-range sequence index");
        }
    }
    const uint32_t B_log = static_cast<uint32_t>(input.logit_token_indices.size());
    if (B_log > cfg.max_logit_rows) {
        return make_error(ErrorCode::InvalidArgument,
                          "logit_token_indices count exceeds configured max_logit_rows");
    }
    for (uint32_t idx : input.logit_token_indices) {
        if (idx >= M) {
            return make_error(ErrorCode::InvalidArgument, "logit_token_indices contains out-of-range index");
        }
    }
    if (input.num_passes < 1 || input.num_passes > cfg.max_loop_passes) {
        return make_error(ErrorCode::InvalidArgument,
                          "Requested num_passes=" + std::to_string(input.num_passes) +
                              " outside [1.." + std::to_string(cfg.max_loop_passes) + "]");
    }

    auto sched = build_visit_schedule(input.num_passes, cfg.mtp_tap_index_mode);
    if (!sched) return std::unexpected(sched.error());

    TargetDispatchPlan plan;
    plan.num_passes = input.num_passes;
    plan.num_visits = static_cast<uint32_t>(sched->size());
    plan.total_tokens = M;
    plan.logit_rows = B_log;
    plan.capture_dspark_taps = (input.num_passes == ModelConfig::default_loop_passes) && input.capture_dspark_taps;
    plan.use_cascade_attention = input.use_cascade_attention && (input.sequences.size() > 1);

    if (M <= 8) {
        plan.moe_regime = MoeRegime::Decode2PassCoalesced;
        plan.use_arena3_int8_mirror = false;
    } else if (M >= INK5_ARENA3_MIN_M && cfg.has_arena3_int8_mirror && input.prefer_arena3_int8_mirror) {
        plan.moe_regime = MoeRegime::PrefillArena3Int8Mirror;
        plan.use_arena3_int8_mirror = true;
    } else {
        plan.moe_regime = MoeRegime::BatchedIndirectSplit;
        plan.use_arena3_int8_mirror = false;
    }

    // Count exact dispatches & intra-encoder barriers matching execute_step() 1-to-1:
    // Embed (1) + per-visit (Family A + Family B + Family C) + FinalNorm/LM Head (2 if B_log>0)
    uint32_t dispatches = 1; // Embed + embed_norm
    uint32_t barriers = 1;

    const bool use_flash_attn = (M > 16u) || plan.use_cascade_attention;
    const bool fuse_sconv_res = can_fuse_sconv_residual(input);
    const bool split_pass_gate = true;
    const bool fuse_pre_attn = !fuse_sconv_res && split_pass_gate;
    const bool fuse_m1_topk = (M == 1u);
    const bool fuse_relpos_kv = (M <= 16u);
    uint32_t max_pos_in_batch = 0u;
    for (uint32_t p : input.token_positions) {
        max_pos_in_batch = std::max(max_pos_in_batch, p);
    }
    const uint32_t valid_kv_len = max_pos_in_batch + 1u;
    const uint32_t max_g_splits = (M == 1u) ? 16u : ((M >= 8u) ? 4u : 8u);
    const uint32_t max_s_splits = (M == 1u) ? 5u  : ((M >= 8u) ? 2u : 5u);
    const uint32_t g_splits = std::clamp((valid_kv_len + 255u) / 256u, 1u, max_g_splits);
    const uint32_t swa_valid = std::min<uint32_t>(valid_kv_len, ModelConfig::swa_window);
    const uint32_t s_splits = std::clamp((swa_valid + 255u) / 256u, 1u, max_s_splits);
    const size_t slot_buf_bytes =
        size_t(cfg.max_chunk_tokens) * ModelConfig::top_k * ModelConfig::d_model * sizeof(uint16_t);
    const uint32_t max_staged_kv = static_cast<uint32_t>(slot_buf_bytes / 4096ull);
    const bool can_stage_kv_base = use_flash_attn && !plan.use_cascade_attention && (input.sequences.size() == 1u);
    bool is_contig_pos = (M > 0u);
    const uint32_t pos0 = (M > 0u) ? input.token_positions[0] : 0u;
    for (uint32_t t = 0u; t < M; ++t) {
        if (input.token_positions[t] != pos0 + t) {
            is_contig_pos = false;
            break;
        }
    }
    const uint32_t prior_swa = std::min<uint32_t>(pos0, ModelConfig::swa_window);
    const uint32_t swa_kv_stride = static_cast<uint32_t>(align_up(size_t(prior_swa + M), 32ull));
    // turbo M >= 256: once-per-visit INT8-g64 -> BF16 dequant of Q/G/K/V (36.00 MiB) / W_O (13.50 MiB) + DenseGemmFp16NA
    const bool plan_is_turbo = (cfg.profile == PrecisionProfile::TurboSafe);
    const size_t plan_k_minus_q =
        align_up(size_t(cfg.max_chunk_tokens) * ModelConfig::q_dim * sizeof(uint16_t), kCachelineSize) * 3ull +
        align_up(size_t(cfg.max_chunk_tokens) * ModelConfig::n_heads * ModelConfig::d_rel * sizeof(float), kCachelineSize) +
        align_up(size_t(cfg.max_chunk_tokens) * ModelConfig::n_heads * sizeof(float), kCachelineSize);
    const bool plan_fuse_par_sconv_attn = (!fuse_sconv_res) && (M >= 2u) &&
        (input.sequences.size() == 1u ||
         (size_t(M) * 3ull * ModelConfig::d_model * sizeof(float) <= plan_k_minus_q));
    const size_t plan_router_buf_bytes =
        size_t(std::max<size_t>(cfg.max_chunk_tokens, 2ull)) * ModelConfig::n_experts * sizeof(float);
    const size_t plan_mlp_stash_bytes =
        16ull + 3ull * ModelConfig::d_model * sizeof(uint16_t);
    const bool plan_can_fuse_par_sconv_mlp = (M > 16u) && plan_fuse_par_sconv_attn &&
        (input.sequences.size() == 1u) && (plan_mlp_stash_bytes <= plan_router_buf_bytes);
    const uint32_t dequant_qkvg_extra = (plan_is_turbo && M >= 256u && slot_buf_bytes >= 37748736ull) ? 1u : 0u;
    const uint32_t dequant_wo_extra   = (plan_is_turbo && M >= 256u && slot_buf_bytes >= 14155776ull) ? 1u : 0u;
    for (size_t vi = 0; vi < sched->size(); ++vi) {
        const auto& v = (*sched)[vi];
        const bool fuse_par_mlp_v = plan_can_fuse_par_sconv_mlp &&
            (vi + 1u < sched->size()) &&
            !(*sched)[vi + 1u].has_controllers &&
            !(*sched)[vi + 1u].is_3_input;
        // Family A: Pre-Attn fused into Embed / prior ResidualMlp when fuse_pre_attn (-48 disp/barriers!),
        // and RelPosClipAndSink + SConvKV fused into 40-TG launch when fuse_relpos_kv (-48 disp/barriers!)
        if (fuse_pre_attn) {
            dispatches += (v.has_controllers ? 6u : 3u) - (fuse_relpos_kv ? 1u : 0u);
            barriers += (v.has_controllers ? 6u : 3u) - (fuse_relpos_kv ? 1u : 0u);
        } else {
            dispatches += ((v.has_controllers && split_pass_gate) ? 7u : 4u) - (fuse_relpos_kv ? 1u : 0u);
            barriers += ((v.has_controllers && split_pass_gate) ? 7u : 4u) - (fuse_relpos_kv ? 1u : 0u);
        }
        dispatches += dequant_qkvg_extra;
        barriers += dequant_qkvg_extra;
        // Family B: (stage_kv_extra ? AttnStageKvHalf) + Attention + (need_attn_stage2 ? SinkReduceAndGate) + (dequant ? W_O dequant) + W_O + (!fuse ? SConvAttn) + ResidualAddCommitAttn
        const uint32_t eff_valid = v.is_global
            ? valid_kv_len
            : std::min<uint32_t>(ModelConfig::swa_window, valid_kv_len);
        const uint32_t kv_stride = static_cast<uint32_t>(align_up(size_t(eff_valid), 32ull));
        const bool linear_swa_visit = !v.is_global && can_stage_kv_base && is_contig_pos &&
            (swa_kv_stride > 0u) && (swa_kv_stride <= max_staged_kv);
        const bool stage_kv_visit = linear_swa_visit ||
            (can_stage_kv_base && (kv_stride > 0u) && (kv_stride <= max_staged_kv));
        const uint32_t stage_kv_extra = linear_swa_visit
            ? (prior_swa > 0u ? 1u : 0u)
            : (stage_kv_visit ? 1u : 0u);
        const uint32_t visit_splits = v.is_global ? g_splits : s_splits;
        const bool need_attn_stage2 = !use_flash_attn && (visit_splits > 1u);
        dispatches += (need_attn_stage2 ? 5u : 4u) + stage_kv_extra + dequant_wo_extra - ((fuse_sconv_res || plan_fuse_par_sconv_attn) ? 1u : 0u);
        barriers += (need_attn_stage2 ? 5u : 4u) + stage_kv_extra + dequant_wo_extra - ((fuse_sconv_res || plan_fuse_par_sconv_attn) ? 1u : 0u);
        // Family C: optional PassGateMlp + RouterTop8 + (!fuse_m1_topk ? MoeBuildPlan) + MoE + (!fuse ? SConvMlp) + ResidualAddCommitMlp
        const bool plan_use_mc_res = (M == 1u) && fuse_pre_attn;
        if (v.has_controllers) {
            const uint32_t pg_mlp_steps = split_pass_gate ? 3u : 1u;
            dispatches += pg_mlp_steps;
            barriers += pg_mlp_steps;
        }
        if (plan.moe_regime == MoeRegime::Decode2PassCoalesced) {
            const bool use_dedup_c2b = (M >= 2u) &&
                (slot_buf_bytes >= size_t(M) * ModelConfig::top_k * ModelConfig::d_model * sizeof(float));
            const uint32_t c2b_combine_extra = use_dedup_c2b ? 1u : 0u;
            const uint32_t skip_last_res_mlp = (plan_use_mc_res && (vi + 1u == sched->size())) ? 1u : 0u;
            dispatches += 6u + c2b_combine_extra - (fuse_sconv_res ? 1u : 0u) - (fuse_m1_topk ? 1u : 0u) - skip_last_res_mlp;
            barriers += 6u + c2b_combine_extra - (fuse_sconv_res ? 1u : 0u) - (fuse_m1_topk ? 1u : 0u) - skip_last_res_mlp;
        } else {
            const uint32_t a3_p2_quant = (plan.use_arena3_int8_mirror && v.is_nvfp4_experts) ? 1u : 0u;
            const uint32_t skip_sconv_mlp = (fuse_sconv_res || fuse_par_mlp_v) ? 1u : 0u;
            dispatches += 10u - skip_sconv_mlp + a3_p2_quant; // RouterTop8 + MoeBuildPlan + GatherSortedIn + Cold/Med/HotGateUp + (Arena3 P2 quant) + HotDown + SerialCombine + (!fuse ? SConvMlp) + ResidualAddCommitMlp
            barriers += 8u - skip_sconv_mlp + a3_p2_quant;   // GatherSortedIn barrier + Phase 1 barrier + (Arena3 P2 quant barrier) + Phase 2 barrier + SerialCombine barrier
        }
    }
    if (B_log > 0) {
        dispatches += 2u; // FinalNormAndTap + 201,088-padded LM Head
        barriers += 1u;
    }

    plan.dispatches_total = dispatches;
    plan.barriers_total = barriers;

    const uint64_t base_b1 = (cfg.profile == PrecisionProfile::Exact)
                                 ? kDecodeExactBytesPerToken
                                 : kDecodeTurboSafeBytesPerToken;
    // Scale proportionally with visit count (N/3) for roofline estimation
    plan.estimated_dram_bytes = (base_b1 * plan.num_visits) / ModelConfig::n_visits;
    plan.visits = std::move(*sched);
    return plan;
}

// -----------------------------------------------------------------------------
// TargetGraph::create
// -----------------------------------------------------------------------------
Result<TargetGraph> TargetGraph::create(
    Metal4Device& device,
    CommandQueue& queue,
    const PipelineRegistry& registry,
    const TargetGraphConfig& cfg,
    ResidencySet* residency_set)
{
    auto layout = ScratchpadLayout::compute(cfg.max_chunk_tokens, cfg.max_logit_rows, cfg.max_loop_passes);
    if (!layout) return std::unexpected(layout.error());

    auto scratch = device.alloc_buffer(layout->total_bytes, BufferStorageMode::Shared, true, "octoling_scratchpad");
    if (!scratch) return std::unexpected(scratch.error());

    auto ring = device.create_command_ring(3, 16, "target_graph");
    if (!ring) return std::unexpected(ring.error());

    auto ch = device.create_timestamp_heap(64, "target_graph_ts");
    if (!ch) return std::unexpected(ch.error());

    if (residency_set && residency_set->valid()) {
        residency_set->add_buffer(*scratch);
        residency_set->commit();
    }

    TargetGraph g;
    g.cfg_ = cfg;
    g.scratch_layout_ = *layout;
    g.device_ = &device;
    g.queue_ = &queue;
    g.registry_ = &registry;
    g.residency_set_ = residency_set;
    g.ring_ = std::move(*ring);
    g.scratchpad_buf_ = std::move(*scratch);
    g.counter_heap_ = std::move(*ch);
    return g;
}

GPUAddress TargetGraph::dspark_tap_buffer_va() const noexcept {
    return scratchpad_buf_.valid() ? (scratchpad_buf_.gpu_address() + scratch_layout_.off_dspark_taps) : 0;
}

GPUAddress TargetGraph::logits_buffer_va() const noexcept {
    return scratchpad_buf_.valid() ? (scratchpad_buf_.gpu_address() + scratch_layout_.off_logits_fp32) : 0;
}

void TargetGraph::set_lora(const LoraAdapter* lora) noexcept {
    lora_ = lora;
    if (lora_ != nullptr && residency_set_ != nullptr && residency_set_->valid()) {
        if (lora_->weights_buffer().valid()) residency_set_->add_buffer(lora_->weights_buffer());
        if (lora_->desc_buffer().valid()) residency_set_->add_buffer(lora_->desc_buffer());
        if (lora_->z_buffer().valid()) residency_set_->add_buffer(lora_->z_buffer());
        residency_set_->commit();
    }
}

bool TargetGraph::reconstruct_sconv_state(
    uint8_t* dst_sconv_state,
    const uint8_t* pre_verify_snapshot,
    uint32_t step_num_tokens,
    uint32_t seq_tok_offset,
    uint32_t accepted_run_len) const noexcept
{
    if (!dst_sconv_state || !pre_verify_snapshot || !scratchpad_buf_.valid()) return false;
    if (step_num_tokens < 2u || step_num_tokens > 8u || accepted_run_len == 0u) return false;
    if (uint64_t(seq_tok_offset) + uint64_t(accepted_run_len) > uint64_t(step_num_tokens)) return false;

    constexpr size_t kTraceBaseOffset = 786432ull; // 768 KiB (clears M<=8 FP32 moe_slot_buf <=576 KiB & PassGate <=227 KiB)
    constexpr size_t kChannelsPerVisit = 6656ull;  // 1024 K + 1024 V + 2304 Attn + 2304 Mlp
    constexpr size_t kVisits = 48ull;
    const size_t slot_buf_bytes =
        size_t(scratch_layout_.max_chunk_tokens) * ModelConfig::top_k * ModelConfig::d_model * sizeof(uint16_t);
    const size_t need_bytes = kTraceBaseOffset + kVisits * size_t(step_num_tokens) * kChannelsPerVisit * sizeof(uint16_t);
    if (slot_buf_bytes < need_bytes) return false;

    const auto* trace = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(scratchpad_buf_.contents()) +
        scratch_layout_.off_moe_slot_buf + kTraceBaseOffset);
    auto* dst = reinterpret_cast<uint16_t*>(dst_sconv_state);
    const auto* snap = reinterpret_cast<const uint16_t*>(pre_verify_snapshot);

    for (size_t v = 0; v < kVisits; ++v) {
        const size_t state_v_base = v * kChannelsPerVisit * 3ull;
        const size_t trace_v_base = v * size_t(step_num_tokens) * kChannelsPerVisit;
        if (accepted_run_len == 1u) {
            const uint16_t* t0 = trace + trace_v_base + size_t(seq_tok_offset) * kChannelsPerVisit;
            for (size_t g = 0; g < kChannelsPerVisit; ++g) {
                const size_t o = state_v_base + g * 3ull;
                dst[o + 0] = snap[o + 1];
                dst[o + 1] = snap[o + 2];
                dst[o + 2] = t0[g];
            }
        } else if (accepted_run_len == 2u) {
            const uint16_t* t0 = trace + trace_v_base + size_t(seq_tok_offset) * kChannelsPerVisit;
            const uint16_t* t1 = t0 + kChannelsPerVisit;
            for (size_t g = 0; g < kChannelsPerVisit; ++g) {
                const size_t o = state_v_base + g * 3ull;
                dst[o + 0] = snap[o + 2];
                dst[o + 1] = t0[g];
                dst[o + 2] = t1[g];
            }
        } else {
            const size_t end = size_t(seq_tok_offset) + size_t(accepted_run_len);
            const uint16_t* t_end3 = trace + trace_v_base + (end - 3ull) * kChannelsPerVisit;
            const uint16_t* t_end2 = trace + trace_v_base + (end - 2ull) * kChannelsPerVisit;
            const uint16_t* t_end1 = trace + trace_v_base + (end - 1ull) * kChannelsPerVisit;
            for (size_t g = 0; g < kChannelsPerVisit; ++g) {
                const size_t o = state_v_base + g * 3ull;
                dst[o + 0] = t_end3[g];
                dst[o + 1] = t_end2[g];
                dst[o + 2] = t_end1[g];
            }
        }
    }
    return true;
}

float TargetGraph::compute_cosine_similarity(
    std::span<const float> a,
    std::span<const float> b) noexcept
{
    if (a.size() != b.size() || a.empty()) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    if (denom <= 1e-12) return 0.0f;
    return static_cast<float>(dot / denom);
}

// -----------------------------------------------------------------------------
// TargetGraph::execute_step (Single MTL4CommandBuffer + Single Compute Encoder)
// -----------------------------------------------------------------------------
Result<TargetStepResult> TargetGraph::execute_step(
    const TargetBatchInput& input,
    SharedEvent* handoff_event,
    uint64_t handoff_signal_value)
{
    if (!queue_ || !registry_ || !scratchpad_buf_.valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "TargetGraph is not initialized");
    }

    const bool do_prof = (input.stage_profile != nullptr);
    using SteadyClock = std::chrono::steady_clock;
    const auto t_wall_start = do_prof ? SteadyClock::now() : SteadyClock::time_point{};

    if (do_prof && !profile_counter_heap_.valid()) {
        if (!device_ || !device_->valid()) {
            return make_error(ErrorCode::DeviceUnavailable, "TargetGraph device unavailable for stage profiling");
        }
        auto pch = device_->create_timestamp_heap(4096, "target_graph_profile_ts");
        if (!pch) return std::unexpected(pch.error());
        profile_counter_heap_ = std::move(*pch);
    }

    auto plan_res = plan_step(cfg_, input);
    if (!plan_res) return std::unexpected(plan_res.error());
    const TargetDispatchPlan& plan = *plan_res;

    if (cfg_.num_layer_descriptors != plan.num_visits) {
        return make_error(
            ErrorCode::InvalidArgument,
            "TargetGraph::execute_step requires num_layer_descriptors == plan.num_visits (" +
                std::to_string(plan.num_visits) + " for N=" + std::to_string(plan.num_passes) +
                ", got " + std::to_string(cfg_.num_layer_descriptors) +
                "); update via set_layer_descriptors() using Ink5Loader::resolve_varloop_descriptors(N)");
    }

    // Stage token metadata & per-visit Ink5VisitArgs into UMA scratchpad
    uint8_t* base_cpu = static_cast<uint8_t*>(scratchpad_buf_.contents());
    const GPUAddress base_va = scratchpad_buf_.gpu_address();
    const uint32_t M = plan.total_tokens;
    const uint32_t B_log = plan.logit_rows;
    const uint32_t B_seq = static_cast<uint32_t>(input.sequences.size());

    // Populate metadata block (reserve first 128 B for local KvPageMeta fallback)
    size_t meta_cur = scratch_layout_.off_token_meta;
    const size_t kv_meta_off = meta_cur;
    const GPUAddress va_kv_meta_local = base_va + kv_meta_off;
    meta_cur = align_up(meta_cur + sizeof(KvPageMeta), kCachelineSize);

    const GPUAddress va_token_ids = base_va + meta_cur;
    std::memcpy(base_cpu + meta_cur, input.token_ids.data(), M * sizeof(TokenId));
    meta_cur = align_up(meta_cur + M * sizeof(TokenId), kCachelineSize);

    const GPUAddress va_token_pos = base_va + meta_cur;
    std::memcpy(base_cpu + meta_cur, input.token_positions.data(), M * sizeof(uint32_t));
    meta_cur = align_up(meta_cur + M * sizeof(uint32_t), kCachelineSize);

    // When using external KvPageMeta (KVCacheManager), translate batch index -> physical slot sequences[idx].seq_id!
    const GPUAddress va_token_seqs = base_va + meta_cur;
    auto* token_seqs_dst = reinterpret_cast<uint32_t*>(base_cpu + meta_cur);
    if (input.va_kv_meta != 0) {
        for (uint32_t t = 0; t < M; ++t) {
            token_seqs_dst[t] = input.sequences[input.token_seq_indices[t]].seq_id;
        }
    } else {
        std::memcpy(token_seqs_dst, input.token_seq_indices.data(), M * sizeof(uint32_t));
    }
    meta_cur = align_up(meta_cur + M * sizeof(uint32_t), kCachelineSize);

    const GPUAddress va_logit_indices = base_va + meta_cur;
    if (B_log > 0) {
        std::memcpy(base_cpu + meta_cur, input.logit_token_indices.data(), B_log * sizeof(uint32_t));
        meta_cur = align_up(meta_cur + B_log * sizeof(uint32_t), kCachelineSize);
    }

    const GPUAddress va_seq_lens_local = base_va + meta_cur;
    auto* seq_lens_dst = reinterpret_cast<uint32_t*>(base_cpu + meta_cur);
    for (uint32_t s = 0; s < B_seq; ++s) {
        seq_lens_dst[s] = input.sequences[s].kv_seq_len + input.sequences[s].num_new_tokens;
    }
    meta_cur = align_up(meta_cur + B_seq * sizeof(uint32_t), kCachelineSize);

    const GPUAddress va_radix_lens_local = base_va + meta_cur;
    auto* radix_lens_dst = reinterpret_cast<uint32_t*>(base_cpu + meta_cur);
    for (uint32_t s = 0; s < B_seq; ++s) {
        radix_lens_dst[s] = input.sequences[s].shared_prefix_len;
    }

    if (input.va_kv_meta == 0 && !input.sequences.empty()) {
        const auto& s0 = input.sequences[0];
        if (s0.va_global_kv_pool != 0 &&
            (s0.va_global_v_pool == 0 || s0.va_global_v_pool == s0.va_global_kv_pool)) {
            return make_error(ErrorCode::InvalidArgument,
                              "Local KvPageMeta fallback requires distinct non-aliasing va_global_v_pool (or pass input.va_kv_meta)");
        }
        if (cfg_.kv_format != KVFormat::BF16) {
            if (s0.va_global_scale_pool != 0 &&
                (s0.va_global_v_scale_pool == 0 || s0.va_global_v_scale_pool == s0.va_global_scale_pool)) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Local KvPageMeta fallback requires distinct va_global_v_scale_pool in T1 mode");
            }
            if (s0.va_swa_scales != 0 &&
                (s0.va_swa_v_scales == 0 || s0.va_swa_v_scales == s0.va_swa_scales)) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Local KvPageMeta fallback requires distinct va_swa_v_scales in T1 mode");
            }
        }
        KvPageMeta kv_meta{};
        kv_meta.va_global_k_pool = s0.va_global_kv_pool;
        kv_meta.va_global_v_pool = s0.va_global_v_pool;
        kv_meta.va_global_k_scales = s0.va_global_scale_pool;
        kv_meta.va_global_v_scales = s0.va_global_v_scale_pool;
        kv_meta.va_page_tables = s0.va_global_page_table;
        kv_meta.va_swa_k_rings = s0.va_swa_k;
        kv_meta.va_swa_v_rings = s0.va_swa_v;
        kv_meta.va_swa_k_scales = s0.va_swa_scales;
        kv_meta.va_swa_v_scales = s0.va_swa_v_scales;
        kv_meta.va_sconv_states = s0.va_sconv_states;
        kv_meta.va_seq_lens = va_seq_lens_local;
        kv_meta.va_radix_prefix_lens = va_radix_lens_local;
        kv_meta.kv_format = (cfg_.kv_format == KVFormat::BF16) ? INK5_KV_FMT_BF16 : INK5_KV_FMT_T1_FP8K_INT8V;
        kv_meta.page_tokens = INK5_KV_PAGE_TOKENS;
        kv_meta.swa_window = INK5_SWA_WINDOW;
        kv_meta.max_pages_per_seq = 16384u;
        kv_meta.page_stride_k_bytes = (cfg_.kv_format == KVFormat::BF16) ? INK5_KV_BF16_PAGE_BYTES : INK5_KV_T1_PAGE_BYTES;
        kv_meta.page_stride_v_bytes = kv_meta.page_stride_k_bytes;
        kv_meta.scale_page_stride_bytes = (cfg_.kv_format == KVFormat::BF16) ? 0u : INK5_KV_T1_SCALE_PAGE_BYTES;
        kv_meta.sconv_seq_stride_bytes = INK5_SCONV_SEQ_STATE_BYTES;
        std::memcpy(base_cpu + kv_meta_off, &kv_meta, sizeof(kv_meta));
    }

    // Seed MoePlanHeader companion pointers once before the single compute encoder
    const GPUAddress va_moe_plan = base_va + scratch_layout_.off_moe_plan;
    {
        MoePlanHeader moe_hdr{};
        moe_hdr.num_tokens = M;
        moe_hdr.regime = (plan.moe_regime == MoeRegime::Decode2PassCoalesced)
                             ? INK5_MOE_REGIME_DECODE_2PASS
                             : INK5_MOE_REGIME_BATCHED;
        moe_hdr.use_arena3_int8 = plan.use_arena3_int8_mirror ? 1u : 0u;
        moe_hdr.va_expert_counts      = va_moe_plan + 128ull;
        moe_hdr.va_expert_offsets     = va_moe_plan + 640ull;
        moe_hdr.va_bucket_expert_ids  = va_moe_plan + 1280ull;
        moe_hdr.va_sorted_token_slots = va_moe_plan + 1792ull;
        std::memcpy(base_cpu + scratch_layout_.off_moe_plan, &moe_hdr, sizeof(moe_hdr));
    }

    // Populate all per-visit Ink5VisitArgs upfront so the single encoder never overwrites prior visits
    auto* visit_args_arr = reinterpret_cast<Ink5VisitArgs*>(base_cpu + scratch_layout_.off_visit_args);
    const bool use_flash_attn = (M > 16u) || plan.use_cascade_attention;
    const bool fuse_sconv_res = can_fuse_sconv_residual(input);
    const bool parallel_sconv = !fuse_sconv_res && (M >= 2u);
    const bool split_pass_gate = (registry_ == nullptr) || registry_->has(KernelId::PassGatePrep3In);
    const bool fuse_pre_attn = !fuse_sconv_res && split_pass_gate &&
        ((registry_ == nullptr) ||
         (registry_->has(KernelId::AttnResReduce1In) && registry_->has(KernelId::AttnResReduce3In)));
    const bool fuse_m1_topk = (M == 1u);
    constexpr uint32_t kArgsFlagMcResidual         = (1u << 13);
    constexpr uint32_t kArgsFlagFuseParSconvAttn   = (1u << 14);
    // Bit 16 reserved by INK5_ARGS_FLAG_SUBSTAGE_MLP in inkling_safe.metal
    constexpr uint32_t kArgsFlagFuseParSconvMlp    = (1u << 17);
    constexpr uint32_t kArgsFlagCommitPrevSconvMlp = (1u << 18);
    const bool fuse_par_sconv_attn = parallel_sconv &&
        (input.sequences.size() == 1u ||
         (size_t(M) * 3ull * ModelConfig::d_model * sizeof(float) <= (scratch_layout_.off_k - scratch_layout_.off_q)));
    const size_t router_buf_bytes =
        size_t(std::max<size_t>(scratch_layout_.max_chunk_tokens, 2ull)) * ModelConfig::n_experts * sizeof(float);
    const size_t mlp_stash_bytes =
        16ull + 3ull * ModelConfig::d_model * sizeof(uint16_t);
    const bool can_fuse_par_sconv_mlp = (M > 16u) && fuse_par_sconv_attn &&
        (B_seq == 1u) && (mlp_stash_bytes <= router_buf_bytes);
    const bool use_mc_res = (M == 1u) && fuse_pre_attn &&
        ((registry_ == nullptr) ||
         (registry_->has(KernelId::SConvAttn) &&
          registry_->has(KernelId::SConvMlp) &&
          registry_->has(KernelId::ResidualAddCommitAttn768) &&
          registry_->has(KernelId::ResidualAddCommitMlp768) &&
          registry_->has(KernelId::PassGateNorm768)));
    const uint32_t pg_m_tiles = (M + 7u) / 8u;
    const uint32_t pg_m_tiles_large = (M + 31u) / 32u;
    const bool use_pg_down_na = (M > 32u) && (registry_ != nullptr) &&
        registry_->has(KernelId::PassGateDownNA) && registry_->has(KernelId::PassGateUpNA);
    const bool use_pg_down_na64 = use_pg_down_na && (M >= 1024u);
    const bool use_pg_up_na = ((M > 32u) || (M == 16u && B_seq == 16u)) && (registry_ != nullptr) &&
        registry_->has(KernelId::PassGateUpNA);
    const size_t slot_buf_bytes =
        size_t(scratch_layout_.max_chunk_tokens) * ModelConfig::top_k * ModelConfig::d_model * sizeof(uint16_t);
    const bool trace_sconv = plan.capture_dspark_taps && (M >= 2u) && (M <= 8u) &&
        (slot_buf_bytes >= 786432ull + 48ull * 8ull * 6656ull * sizeof(uint16_t));
    uint32_t max_pos_in_batch = 0u;
    for (uint32_t p : input.token_positions) {
        max_pos_in_batch = std::max(max_pos_in_batch, p);
    }
    const uint32_t valid_kv_len = max_pos_in_batch + 1u;
    const uint32_t max_staged_kv = static_cast<uint32_t>(slot_buf_bytes / 4096ull);
    const bool has_staged_kv_pso = (registry_ != nullptr) &&
        registry_->has(KernelId::AttnStageKvHalf) &&
        registry_->has(KernelId::AttnFlashPrefillStagedNA);
    const bool can_stage_kv_base = use_flash_attn && !plan.use_cascade_attention &&
        (input.sequences.size() == 1u) && has_staged_kv_pso;
    bool is_contig_pos = (M > 0u);
    const uint32_t pos0 = (M > 0u) ? input.token_positions[0] : 0u;
    for (uint32_t t = 0u; t < M; ++t) {
        if (input.token_positions[t] != pos0 + t) {
            is_contig_pos = false;
            break;
        }
    }
    const uint32_t prior_swa = std::min<uint32_t>(pos0, ModelConfig::swa_window);
    const uint32_t swa_kv_stride = static_cast<uint32_t>(align_up(size_t(prior_swa + M), 32ull));
    const uint32_t max_g_splits = (M == 1u) ? 16u : ((M >= 8u) ? 4u : 8u);
    const uint32_t max_s_splits = (M == 1u) ? 5u  : ((M >= 8u) ? 2u : 5u);
    const uint32_t g_splits = std::clamp((valid_kv_len + 255u) / 256u, 1u, max_g_splits);
    const uint32_t swa_valid = std::min<uint32_t>(valid_kv_len, ModelConfig::swa_window);
    const uint32_t s_splits = std::clamp((swa_valid + 255u) / 256u, 1u, max_s_splits);
    const bool fuse_relpos_kv = (M <= 16u) && (registry_ != nullptr) && registry_->has(KernelId::RelPosClipAndSink);
    const uint32_t base_flags =
        (use_flash_attn ? INK5_ARGS_FLAG_PREFILL : 0u) |
        (plan.capture_dspark_taps ? INK5_ARGS_FLAG_CAPTURE_TAPS : 0u) |
        (plan.use_cascade_attention ? INK5_ARGS_FLAG_CASCADE_ATTN : 0u) |
        (plan.num_passes != ModelConfig::default_loop_passes ? INK5_ARGS_FLAG_VARLOOP : 0u) |
        (fuse_sconv_res ? INK5_ARGS_FLAG_FUSE_SCONV_RES : 0u) |
        (split_pass_gate ? INK5_ARGS_FLAG_SPLIT_PASS_GATE : 0u) |
        (parallel_sconv ? INK5_ARGS_FLAG_PARALLEL_SCONV : 0u) |
        (fuse_m1_topk ? INK5_ARGS_FLAG_FUSE_M1_TOPK : 0u) |
        (plan.use_arena3_int8_mirror ? INK5_ARGS_FLAG_USE_ARENA3 : 0u) |
        (use_mc_res ? kArgsFlagMcResidual : 0u) |
        (fuse_par_sconv_attn ? kArgsFlagFuseParSconvAttn : 0u);

    auto fuse_par_mlp_at = [&](size_t idx) -> bool {
        return can_fuse_par_sconv_mlp && (idx + 1u < plan.visits.size()) &&
               !plan.visits[idx + 1u].has_controllers && !plan.visits[idx + 1u].is_3_input;
    };

    for (size_t i = 0; i < plan.visits.size(); ++i) {
        const auto& v = plan.visits[i];
        const uint32_t eff_valid = v.is_global
            ? valid_kv_len
            : std::min<uint32_t>(ModelConfig::swa_window, valid_kv_len);
        const uint32_t kv_stride = static_cast<uint32_t>(align_up(size_t(eff_valid), 32ull));
        const bool linear_swa_visit = !v.is_global && can_stage_kv_base && is_contig_pos &&
            (swa_kv_stride > 0u) && (swa_kv_stride <= max_staged_kv);
        const bool stage_kv_visit = linear_swa_visit ||
            (can_stage_kv_base && (kv_stride > 0u) && (kv_stride <= max_staged_kv));
        Ink5VisitArgs a{};
        a.va_x_residual       = base_va + scratch_layout_.off_hidden_a;
        a.va_attn_res_blocks  = base_va + scratch_layout_.off_attn_res_blocks;
        a.va_prev_pass_blocks = base_va + scratch_layout_.off_prev_pass_blocks;
        a.va_x_q              = base_va + scratch_layout_.off_x_q;
        a.va_x_k              = v.is_3_input ? (base_va + scratch_layout_.off_x_k) : a.va_x_q;
        a.va_x_v              = v.is_3_input ? (base_va + scratch_layout_.off_x_v) : a.va_x_q;
        a.va_q_buf            = base_va + scratch_layout_.off_q;
        a.va_g_buf            = base_va + scratch_layout_.off_gate_attn;
        a.va_k_buf            = base_va + scratch_layout_.off_k;
        a.va_v_buf            = base_va + scratch_layout_.off_v;
        a.va_r_buf            = base_va + scratch_layout_.off_wr;
        a.va_sink_buf         = base_va + scratch_layout_.off_sink;
        a.va_attn_out         = base_va + scratch_layout_.off_attn_out;
        a.va_splitk_scratch   = base_va + scratch_layout_.off_splitk_partial;
        a.va_moe_in           = base_va + scratch_layout_.off_x_mlp;
        a.va_router_topk_ids  = base_va + scratch_layout_.off_topk_indices;
        a.va_router_topk_weights = base_va + scratch_layout_.off_topk_weights;
        a.va_moe_h_ff         = base_va + scratch_layout_.off_moe_h_ff;
        a.va_sublayer_out     = base_va + scratch_layout_.off_moe_expert_out;
        a.va_dspark_tap_buf   = base_va + scratch_layout_.off_dspark_taps;
        a.va_token_positions  = va_token_pos;
        a.va_token_seq_ids    = va_token_seqs;
        a.va_moe_plan         = va_moe_plan;
        a.va_kv_meta          = (input.va_kv_meta != 0) ? input.va_kv_meta : va_kv_meta_local;
        a.visit_idx           = v.visit_idx;
        a.num_tokens          = M;
        a.num_seqs            = B_seq;
        a.split_k_partitions  = v.is_global ? g_splits : s_splits;
        a.active_num_passes   = plan.num_passes;
        a.flags               = base_flags
                              | ((fuse_pre_attn && i == 0u) ? INK5_ARGS_FLAG_FUSE_PRE_ATTN : 0u)
                              | ((fuse_pre_attn && (i + 1u < plan.visits.size())) ? INK5_ARGS_FLAG_FUSE_NEXT_PRE_ATTN : 0u)
                              | (stage_kv_visit ? INK5_ARGS_FLAG_STAGED_KV_HALF : 0u)
                              | (linear_swa_visit ? INK5_ARGS_FLAG_LINEAR_SWA_KV : 0u)
                              | (fuse_par_mlp_at(i) ? kArgsFlagFuseParSconvMlp : 0u)
                              | ((i > 0u && fuse_par_mlp_at(i - 1u)) ? kArgsFlagCommitPrevSconvMlp : 0u);
        a.va_router_logits    = (M <= 16u || can_fuse_par_sconv_mlp) ? (base_va + scratch_layout_.off_router_logits) : 0;
        a.logit_rows          = B_log;
        a.kv_stage_valid_len  = stage_kv_visit ? valid_kv_len : 0u;
        a.va_moe_slot_buf     = base_va + scratch_layout_.off_moe_slot_buf;
        a.va_sconv_trace      = trace_sconv ? (base_va + scratch_layout_.off_moe_slot_buf + 786432ull) : 0ull;
        a.va_hidden_b         = base_va + scratch_layout_.off_hidden_b;
        visit_args_arr[i] = a;
    }

    // Acquire triple-buffered MTL4CommandAllocator + MTL4CommandBuffer
    // Optional GoldenDumpData GPU capture buffer (Tier 1 L0..L47 parity & varloop pass-end states)
    const bool cap_hidden = (input.golden_dump != nullptr) && input.golden_dump->capture_hidden_states;
    const bool cap_router = (input.golden_dump != nullptr) && input.golden_dump->capture_router_top8;
    const bool cap_pass   = (input.golden_dump != nullptr) && input.golden_dump->capture_pass_end_states;
    const bool cap_any    = cap_hidden || cap_router || cap_pass;

    const size_t hidden_bytes_per_visit = size_t(M) * ModelConfig::d_model * sizeof(float);
    const size_t ridx_bytes_per_visit   = size_t(M) * ModelConfig::top_k * sizeof(uint32_t);
    const size_t rw_bytes_per_visit     = size_t(M) * ModelConfig::top_k * sizeof(float);
    size_t off_cap_hidden   = 0;
    size_t off_cap_ridx     = 0;
    size_t off_cap_rw       = 0;
    size_t off_cap_pass_end = 0;
    MetalBuffer cap_buf;
    bool cap_gpu_submitted = false;
    bool cap_gpu_done = false;

    struct CapResidencyGuard {
        ResidencySet* rs = nullptr;
        const MetalBuffer* buf = nullptr;
        TripleBufferedCommandRing* ring = nullptr;
        bool* submitted = nullptr;
        bool* done = nullptr;
        ~CapResidencyGuard() {
            if (buf && buf->valid() && rs && rs->valid()) {
                if (submitted && *submitted && done && !*done && ring) {
                    (void)ring->wait_all(5000);
                }
                rs->remove_buffer(*buf);
                rs->commit();
            }
        }
    } cap_guard{residency_set_, &cap_buf, &ring_, &cap_gpu_submitted, &cap_gpu_done};

    if (cap_any) {
        if (!device_ || !device_->valid()) {
            return make_error(ErrorCode::DeviceUnavailable, "TargetGraph device unavailable for golden_dump capture");
        }
        size_t cap_cur = 0;
        auto cap_alloc = [&](size_t bytes) -> size_t {
            const size_t off = align_up(cap_cur, kCachelineSize);
            cap_cur = align_up(off + bytes, kCachelineSize);
            return off;
        };
        if (cap_hidden) {
            off_cap_hidden = cap_alloc(plan.visits.size() * hidden_bytes_per_visit);
        }
        if (cap_router) {
            off_cap_ridx = cap_alloc(plan.visits.size() * ridx_bytes_per_visit);
            off_cap_rw   = cap_alloc(plan.visits.size() * rw_bytes_per_visit);
        }
        if (cap_pass) {
            off_cap_pass_end = cap_alloc(size_t(plan.num_passes) * hidden_bytes_per_visit);
        }
        const size_t cap_total = align_up(std::max<size_t>(cap_cur, kPageSize), kPageSize);
        auto cb_res = device_->alloc_buffer(cap_total, BufferStorageMode::Shared, true, "golden_dump_capture");
        if (!cb_res) return std::unexpected(cb_res.error());
        cap_buf = std::move(*cb_res);
        if (residency_set_ && residency_set_->valid()) {
            residency_set_->add_buffer(cap_buf);
            residency_set_->commit();
        }
    }

    const auto t_encode_start = do_prof ? SteadyClock::now() : SteadyClock::time_point{};
    auto slot_res = ring_.acquire_and_begin(5000);
    if (!slot_res) return std::unexpected(slot_res.error());
    auto* slot = *slot_res;

    auto enc_res = slot->command_buffer.compute_encoder();
    if (!enc_res) return std::unexpected(enc_res.error());
    auto& enc = *enc_res;

    const uint32_t ts_start = counter_cursor_;
    const uint32_t ts_end = ts_start + 1;
    counter_cursor_ = (counter_cursor_ + 2) % static_cast<uint32_t>(counter_heap_.count());

    enc.write_timestamp(counter_heap_, ts_start, TimestampGranularity::Relaxed);
    enc.set_argument_table(slot->argument_table);

    std::vector<ProfileStage> sample_stages;
    if (do_prof) {
        profile_counter_heap_.invalidate(0, profile_counter_heap_.count());
        sample_stages.reserve(1024);
        enc.write_timestamp(profile_counter_heap_, 0, TimestampGranularity::Precise);
    }
    auto mark_stage = [&](ProfileStage st) {
        if (!do_prof) return;
        const size_t idx = sample_stages.size() + 1;
        if (idx < profile_counter_heap_.count()) {
            enc.write_timestamp(profile_counter_heap_, idx, TimestampGranularity::Precise);
            sample_stages.push_back(st);
        }
    };

    uint32_t actual_dispatches = 0;
    uint32_t actual_barriers = 0;

    auto dispatch_if_present = [&](KernelId kid, Size3D grid, Size3D tg) {
        const ComputePipeline* pso = registry_->find(kid);
        if (!pso) return;
        enc.set_pipeline(*pso);
        enc.dispatch_threadgroups(grid, tg);
        ++actual_dispatches;
    };

    auto dispatch_indirect_if_present = [&](KernelId kid, GPUAddress ind_addr, Size3D tg) {
        const ComputePipeline* pso = registry_->find(kid);
        if (!pso) return;
        enc.set_pipeline(*pso);
        enc.dispatch_threadgroups_indirect(ind_addr, tg);
        ++actual_dispatches;
    };

    auto emit_barrier = [&]() {
        enc.barrier(VisibilityOptions::Device);
        ++actual_barriers;
    };

    // Bind global descriptor at buffer(0); fuse Visit 0 Pre-Attn when fuse_pre_attn is active
    slot->argument_table.set_address(cfg_.va_global_descriptor, 0);
    slot->argument_table.set_address(va_token_ids, 1);
    slot->argument_table.set_address(base_va + scratch_layout_.off_hidden_a, 2);
    slot->argument_table.set_address(input.va_vision_embeddings, 3);
    slot->argument_table.set_address(fuse_pre_attn ? cfg_.va_layer_descriptors : 0, 4);
    slot->argument_table.set_address(fuse_pre_attn ? (base_va + scratch_layout_.off_visit_args) : 0, 5);
    if (lora_ != nullptr) {
        slot->argument_table.set_address(lora_->desc_va(), 6);
        slot->argument_table.set_address(lora_->z_va(), 7);
    }
    const KernelId embed_k = (lora_ != nullptr && lora_->has_embed())
                                 ? KernelId::LoraEmbedLookupNorm
                                 : KernelId::EmbedLookupNorm;
    dispatch_if_present(embed_k, {M, 1, 1}, {256, 1, 1});
    mark_stage(ProfileStage::Embed);
    emit_barrier();

    const bool is_turbo = (cfg_.profile == PrecisionProfile::TurboSafe);
    const KernelId small_na_k = is_turbo ? KernelId::DenseGemmInt8G64SmallNA : KernelId::DenseGemmFp16SmallNA;
    const bool has_small_na = registry_->has(small_na_k);
    // turbo M >= 256: once-per-visit INT8-g64 -> BF16 dequant into dead slot buf + proven exact-path DenseGemmFp16NA
    const bool has_dequant_fp16na = registry_->has(KernelId::DenseDequantInt8G64) && registry_->has(KernelId::DenseGemmFp16NA);
    const bool dequant_qkvg = is_turbo && (M >= 256u) && (slot_buf_bytes >= 37748736ull) && has_dequant_fp16na;
    const bool dequant_wo   = is_turbo && (M >= 256u) && (slot_buf_bytes >= 14155776ull) && has_dequant_fp16na;
    // G17S occupancy duality for Safe reduction kernels:
    //   M <= 16 (grid < 40 cores): pure <3,24> {768,1,1} triples warp MLP (24 vs 8 warps) & eliminates spills!
    //   M >  16 (grid >= 40 cores): pure <9,8> {256,1,1} achieves 4 TGs/core = 32/32 warps/core (vs 24/32)!
    const bool use_pg_norm_768  = (M <= 16u) && registry_->has(KernelId::PassGateNorm768);
    const bool use_res_attn_768 = (M <= 16u) && registry_->has(KernelId::ResidualAddCommitAttn768);
    const bool use_res_mlp_768  = (M <= 16u) && registry_->has(KernelId::ResidualAddCommitMlp768);

    // Encode all logical visits in ONE compute encoder!
    for (size_t i = 0; i < plan.visits.size(); ++i) {
        const auto& v = plan.visits[i];
        const GPUAddress va_layer_desc =
            cfg_.va_layer_descriptors + static_cast<GPUAddress>(v.visit_idx) * sizeof(LayerDescriptor);
        const GPUAddress va_visit_args =
            base_va + scratch_layout_.off_visit_args + static_cast<GPUAddress>(i) * sizeof(Ink5VisitArgs);

        slot->argument_table.set_address(va_layer_desc, 0);
        slot->argument_table.set_address(va_visit_args, 1);
        slot->argument_table.set_address(cfg_.va_global_descriptor, 2);

        // --- Family A: Pre-Attention (Prep/AttnRes fused into Embed/prior ResidualMlp when fuse_pre_attn) + Q/G/K/V -> RelPos/Sink -> SConvKV ---
        if (v.has_controllers) {
            if (split_pass_gate) {
                if (!fuse_pre_attn) {
                    dispatch_if_present(KernelId::PassGatePrep3In, {M, 1, 1}, {256, 1, 1});
                    emit_barrier();
                }
                if (use_pg_down_na) {
                    dispatch_if_present(KernelId::PassGateDownNA, {use_pg_down_na64 ? 3u : 6u, pg_m_tiles_large, 1u}, {128u, 1u, 1u});
                } else {
                    dispatch_if_present(KernelId::PassGateDown, {96, pg_m_tiles, 1}, {64, 1, 1});
                }
                emit_barrier();
                if (use_pg_up_na) {
                    dispatch_if_present(KernelId::PassGateUpNA, {108u, pg_m_tiles_large, 1u}, {128u, 1u, 1u});
                } else {
                    dispatch_if_present(KernelId::PassGateUp, {108, pg_m_tiles, 1}, {128, 1, 1});
                }
                emit_barrier();
                if (use_mc_res) {
                    dispatch_if_present(KernelId::PassGateNorm768, {36u, 3u, 1u}, {64u, 1u, 1u});
                } else {
                    const bool use_attn_pg_768 = use_pg_norm_768 && (M * 3u <= 40u);
                    dispatch_if_present(use_attn_pg_768 ? KernelId::PassGateNorm768 : KernelId::PassGateNorm,
                                        {M, 3, 1}, {use_attn_pg_768 ? 768u : 256u, 1, 1});
                }
            } else {
                dispatch_if_present(KernelId::PassGate3In, {M * 3, 1, 1}, {256, 1, 1});
            }
            mark_stage(ProfileStage::PassGateAttn);
            emit_barrier();
        } else if (!fuse_pre_attn) {
            dispatch_if_present(v.is_3_input ? KernelId::AttnResReduce3In : KernelId::AttnResReduce1In,
                                {M, 1, 1}, {256, 1, 1});
            mark_stage(ProfileStage::AttnRes);
            emit_barrier();
        }

        if (M == 1u) {
            // Balanced 256-TG 32-row Q/G/K/V decode GEMV (96 Q + 96 G + 32 K + 32 V -> full resident waves)
            dispatch_if_present(is_turbo ? KernelId::QkvgDecodeInt8G64 : KernelId::QkvgDecodeBf16,
                                {256, M, 1}, {128, 1, 1});
        } else if (dequant_qkvg) {
            // Once-per-visit Q/G/K/V INT8-g64 -> BF16 [8192, 2304] (36.00 MiB) into dead slot buf, then DenseGemmFp16NA
            dispatch_if_present(KernelId::DenseDequantInt8G64, {36u, 128u, 1u}, {128u, 1u, 1u});
            mark_stage(ProfileStage::Qkvg);
            emit_barrier();
            dispatch_if_present(KernelId::DenseGemmFp16NA, {128u, (M + 63u) / 64u, 1u}, {128u, 1u, 1u});
        } else if (is_turbo && has_small_na) {
            // 8.0 KiB (4 TGs/core = 160 TGs/wave) occupancy-safe N_TILE=32 INT8-g64 NA across ALL M >= 2!
            dispatch_if_present(KernelId::DenseGemmInt8G64SmallNA, {256u, (M + 63u) / 64u, 1u}, {128u, 1u, 1u});
        } else if (!is_turbo && M <= 32u && has_small_na) {
            // 8.0 KiB (4 TGs/core = 160 TGs/wave) single-wave BF16 SmallNA for M in 2..32
            dispatch_if_present(KernelId::DenseGemmFp16SmallNA, {128u, 1u, 1u}, {128u, 1u, 1u});
        } else {
            dispatch_if_present(is_turbo ? KernelId::DenseGemmInt8G64NA : KernelId::DenseGemmFp16NA,
                                {128, (M + 63) / 64, 1}, {128, 1, 1});
        }
        mark_stage(ProfileStage::Qkvg);
        // Mandatory RAW/WAW barrier: Q/G/K/V writes va_q_buf, which RelPosClipAndSink clips/scales in-place!
        emit_barrier();
        const ProfileStage attn_stage = v.is_global ? ProfileStage::AttnGlobal : ProfileStage::AttnSwa;
        const uint32_t eff_valid = v.is_global
            ? valid_kv_len
            : std::min<uint32_t>(ModelConfig::swa_window, valid_kv_len);
        const uint32_t kv_stride = static_cast<uint32_t>(align_up(size_t(eff_valid), 32ull));
        const bool linear_swa_visit = !v.is_global && can_stage_kv_base && is_contig_pos &&
            (swa_kv_stride > 0u) && (swa_kv_stride <= max_staged_kv);
        const bool stage_kv_visit = linear_swa_visit ||
            (can_stage_kv_base && (kv_stride > 0u) && (kv_stride <= max_staged_kv));

        if (M > 16u && registry_->has(KernelId::RelPosClipSinkNA)) {
            dispatch_if_present(KernelId::RelPosClipSinkNA, {14u, (M + 31u) / 32u, 1u}, {128u, 1u, 1u});
            mark_stage(ProfileStage::RelPosSink);
            emit_barrier();
            if (linear_swa_visit && prior_swa > 0u) {
                dispatch_if_present(KernelId::AttnStageKvHalf, {(prior_swa + 31u) / 32u, 16u, 1u}, {128u, 1u, 1u});
                mark_stage(attn_stage);
                emit_barrier();
            }
            dispatch_if_present(v.is_dynamic_kv_sconv ? KernelId::SConvKVDynamicValueNorm
                                                      : KernelId::SConvKVStaticValueNorm,
                                {2u, M, 1u}, {256u, 1u, 1u});
            mark_stage(ProfileStage::SConvKvStore);
            emit_barrier();
        } else if (fuse_relpos_kv) {
            // Fused 32-TG x 256-thread launch: tgid.x 0..23 = 8-warp Q RelPos+Clip+Sink, tgid.x 24..31 = 2x K/V SConv+ValueNorm+KV Store!
            dispatch_if_present(KernelId::RelPosClipAndSink, {32u, M, 1u}, {256u, 1u, 1u});
            mark_stage(ProfileStage::RelPosSink);
            emit_barrier();
        } else {
            dispatch_if_present(KernelId::RelPosClipAndSink, {M, 24u, 1u}, {128u, 1u, 1u});
            mark_stage(ProfileStage::RelPosSink);
            emit_barrier();
            if (linear_swa_visit && prior_swa > 0u) {
                dispatch_if_present(KernelId::AttnStageKvHalf, {(prior_swa + 31u) / 32u, 16u, 1u}, {128u, 1u, 1u});
                mark_stage(attn_stage);
                emit_barrier();
            }
            dispatch_if_present(v.is_dynamic_kv_sconv ? KernelId::SConvKVDynamicValueNorm
                                                      : KernelId::SConvKVStaticValueNorm,
                                {M > 16u ? 2u : 16u, M, 1u}, {M > 16u ? 256u : 128u, 1u, 1u});
            mark_stage(ProfileStage::SConvKvStore);
            emit_barrier();
        }

        // --- Family B: Hybrid 5:1 Attention + Stage-2-Only Sink Reduce (!use_flash_attn && splits > 1) + W_O + SConvAttn + Residual Commit ---
        if (use_flash_attn) {
            if (linear_swa_visit) {
                // Prior SWA (if any) was staged before SConvKVStaticValueNorm, and current M tokens were
                // written directly into linear SLC half staging -> launch 1 Q-tile/TG (8 tok/TG) directly!
                dispatch_if_present(KernelId::AttnFlashPrefillStagedNA,
                                    {(M + 7u) / 8u, ModelConfig::n_kv_heads, 1u}, {128u, 1u, 1u});
            } else if (stage_kv_visit) {
                dispatch_if_present(KernelId::AttnStageKvHalf, {kv_stride / 32u, 16u, 1u}, {128u, 1u, 1u});
                mark_stage(attn_stage);
                emit_barrier();
                dispatch_if_present(KernelId::AttnFlashPrefillStagedNA,
                                    {(M + 7u) / 8u, ModelConfig::n_kv_heads, 1u}, {128u, 1u, 1u});
            } else {
                dispatch_if_present(plan.use_cascade_attention ? KernelId::AttnCascadeMultiAgentNA
                                                               : KernelId::AttnFlashPrefillNA,
                                    {(M + 19u) / 20u, ModelConfig::n_kv_heads, 1u}, {128u, 1u, 1u});
            }
        } else if (v.is_global) {
            const uint32_t g_heads = (g_splits == 1u && M <= 2u) ? ModelConfig::n_heads : ModelConfig::n_kv_heads;
            dispatch_if_present(KernelId::AttnGlobalSplitK, {g_splits, g_heads, M}, {128, 1, 1});
        } else {
            const uint32_t s_heads = (s_splits == 1u && M <= 2u) ? ModelConfig::n_heads : ModelConfig::n_kv_heads;
            dispatch_if_present(KernelId::AttnSwaDecode40TG, {s_splits, s_heads, M}, {128, 1, 1});
        }
        mark_stage(attn_stage);
        emit_barrier();

        // FlashPrefillNA / CascadeMultiAgentNA and single-split decode fuse sink + output gate; multi-split Split-K uses Stage-2 reduce
        const uint32_t visit_splits = v.is_global ? g_splits : s_splits;
        if (!use_flash_attn && visit_splits > 1u) {
            dispatch_if_present(KernelId::AttnSinkReduceAndGate, {ModelConfig::n_heads, M, 1}, {128, 1, 1});
            mark_stage(ProfileStage::AttnStage2);
            emit_barrier();
        }

        if (M == 1u) {
            // 144-TG 16-row W_O decode GEMV (6.0 KiB TGEM -> 200 resident TGs -> 1 single wave!)
            dispatch_if_present(is_turbo ? KernelId::WoDecodeInt8G64 : KernelId::WoDecodeBf16,
                                {144u, M, 1u}, {128u, 1u, 1u});
        } else if (dequant_wo) {
            // Once-per-visit W_O INT8-g64 -> BF16 [2304, 3072] (13.50 MiB) into dead slot buf, then DenseGemmFp16NA
            dispatch_if_present(KernelId::DenseDequantInt8G64, {48u, 36u, 1u}, {128u, 1u, 1u});
            mark_stage(ProfileStage::WoProj);
            emit_barrier();
            dispatch_if_present(KernelId::DenseGemmFp16NA, {36u, (M + 63u) / 64u, 1u}, {128u, 1u, 1u});
        } else if (is_turbo && has_small_na) {
            // 8.0 KiB (4 TGs/core = 160 TGs/wave) pipelined N_TILE=32 INT8-g64 W_O NA across ALL M >= 2!
            dispatch_if_present(KernelId::DenseGemmInt8G64SmallNA, {72u, (M + 63u) / 64u, 1u}, {128u, 1u, 1u});
        } else if (!is_turbo && M <= 32u) {
            // 72-TG N_TILE=32 W_O BF16 NA GEMM (8.0 KiB SmallNA -> 4 TGs/core = 160 TGs/wave)
            dispatch_if_present(has_small_na ? KernelId::DenseGemmFp16SmallNA : KernelId::DenseGemmFp16NA,
                                {72u, 1u, 1u}, {128u, 1u, 1u});
        } else {
            dispatch_if_present(is_turbo ? KernelId::DenseGemmInt8G64NA : KernelId::DenseGemmFp16NA,
                                {36u, (M + 63u) / 64u, 1u}, {128u, 1u, 1u});
        }
        mark_stage(ProfileStage::WoProj);
        emit_barrier();
        if (lora_ != nullptr && lora_->has_wo(v.physical_layer_id)) {
            dispatch_if_present(KernelId::LoraWoAdd, {M, 1u, 1u}, {256u, 1u, 1u});
            mark_stage(ProfileStage::WoProj);
            emit_barrier();
        }

        // Post-W_O attn_sconv (fused into ResidualAddCommitAttn when single-tok/seq OR fuse_par_sconv_attn) -> post-attention residual update + pre-MLP AttnRes
        if (!fuse_sconv_res && !fuse_par_sconv_attn) {
            dispatch_if_present(KernelId::SConvAttn, {36, parallel_sconv ? M : B_seq, 1}, {64, 1, 1});
            mark_stage(ProfileStage::SConvAttn);
            emit_barrier();
        }
        if (use_mc_res && v.has_controllers) {
            dispatch_if_present(KernelId::ResidualAddCommitAttn768, {36u, 1u, 1u}, {64u, 1u, 1u});
        } else {
            dispatch_if_present(use_res_attn_768 ? KernelId::ResidualAddCommitAttn768 : KernelId::ResidualAddCommitAttn,
                                {M, 1, 1}, {use_res_attn_768 ? 768u : 256u, 1, 1});
        }
        mark_stage(ProfileStage::ResidualAttn);
        emit_barrier();

        // --- Family C: MoE PassGate (coalesced split) + Router Top-8 + (!fuse_m1_topk ? MoeBuildPlan) + MoE + SConvMlp + Post-MLP Commit ---
        if (v.has_controllers) {
            if (split_pass_gate) {
                if (use_pg_down_na) {
                    dispatch_if_present(KernelId::PassGateDownNA, {use_pg_down_na64 ? 1u : 2u, pg_m_tiles_large, 1u}, {128u, 1u, 1u});
                } else if (use_mc_res) {
                    dispatch_if_present(KernelId::PassGateDown, {64u, 1u, 1u}, {32u, 1u, 1u});
                } else {
                    dispatch_if_present(KernelId::PassGateDown, {32, pg_m_tiles, 1}, {64, 1, 1});
                }
                emit_barrier();
                if (use_pg_up_na) {
                    dispatch_if_present(KernelId::PassGateUpNA, {36u, pg_m_tiles_large, 1u}, {128u, 1u, 1u});
                } else {
                    dispatch_if_present(KernelId::PassGateUp, {36, pg_m_tiles, 1}, {128, 1, 1});
                }
                emit_barrier();
                if (use_mc_res) {
                    dispatch_if_present(KernelId::PassGateNorm768, {36u, 1u, 1u}, {64u, 1u, 1u});
                } else {
                    dispatch_if_present(use_pg_norm_768 ? KernelId::PassGateNorm768 : KernelId::PassGateNorm,
                                        {M, 1, 1}, {use_pg_norm_768 ? 768u : 256u, 1, 1});
                }
            } else {
                dispatch_if_present(KernelId::PassGateMlp, {M, 1, 1}, {256, 1, 1});
            }
            mark_stage(ProfileStage::PassGateMlp);
            emit_barrier();
        }
        if (M > 32u && registry_->has(KernelId::RouterTop8NA)) {
            dispatch_if_present(KernelId::RouterTop8NA, {(M + 15u) / 16u, 1u, 1u}, {128u, 1u, 1u});
        } else {
            const uint32_t router_grid_y = (M <= 16u) ? 64u : 1u;
            const uint32_t router_tg_x   = (M <= 16u) ? 64u : 128u;
            dispatch_if_present(KernelId::RouterTop8, {M, router_grid_y, 1}, {router_tg_x, 1, 1});
        }
        mark_stage(ProfileStage::RouterTop8);
        emit_barrier();
        if (!fuse_m1_topk) {
            const uint32_t plan_tg_x = (M <= 16u) ? std::clamp(((M + 3u) & ~3u) * 32u, 128u, 512u) : 128u;
            dispatch_if_present(KernelId::MoeBuildPlan, {1, 1, 1}, {plan_tg_x, 1, 1});
            mark_stage(ProfileStage::MoeBuildPlan);
            emit_barrier();
        }

        if (plan.moe_regime == MoeRegime::Decode2PassCoalesced) {
            const KernelId c2a = v.is_nvfp4_experts
                                     ? KernelId::MoeDecodeC2aNvfp4
                                     : (is_turbo ? KernelId::MoeDecodeC2aInt8G64 : KernelId::MoeDecodeC2aMxfp8);
            const KernelId c2b = v.is_nvfp4_experts
                                     ? KernelId::MoeDecodeC2bCombineNvfp4
                                     : (is_turbo ? KernelId::MoeDecodeC2bCombineInt8G64 : KernelId::MoeDecodeC2bCombineMxfp8);
            if (M == 1u) {
                dispatch_if_present(c2a, {144, 1, 1}, {128, 1, 1});
            } else {
                dispatch_indirect_if_present(
                    c2a, va_moe_plan + offsetof(MoePlanHeader, decode_c2a_dispatch), {128, 1, 1});
            }
            mark_stage(v.is_nvfp4_experts ? ProfileStage::MoeC2aNvfp4 : ProfileStage::MoeC2aLast4);
            emit_barrier();
            const bool use_dedup_c2b = (M >= 2u) &&
                (slot_buf_bytes >= size_t(M) * ModelConfig::top_k * ModelConfig::d_model * sizeof(float));
            if (use_dedup_c2b) {
                slot->argument_table.set_address(base_va + scratch_layout_.off_moe_slot_buf, 3);
                dispatch_indirect_if_present(
                    c2b, va_moe_plan + offsetof(MoePlanHeader, decode_c2b_dispatch), {128, 1, 1});
                mark_stage(v.is_nvfp4_experts ? ProfileStage::MoeC2bNvfp4 : ProfileStage::MoeC2bLast4);
                emit_barrier();
                dispatch_if_present(KernelId::MoeBatchedSerialCombine, {18u, (M + 3u) / 4u, 1u}, {128, 1, 1});
                mark_stage(ProfileStage::MoeSerialCombine);
                emit_barrier();
            } else {
                dispatch_if_present(c2b, {144, M, 1}, {128, 1, 1});
                mark_stage(v.is_nvfp4_experts ? ProfileStage::MoeC2bNvfp4 : ProfileStage::MoeC2bLast4);
                emit_barrier();
            }
            if (lora_ != nullptr && lora_->has_moe_down(v.physical_layer_id)) {
                dispatch_if_present(KernelId::LoraMoeDownDecodeAdd, {M, 1u, 1u}, {256u, 1u, 1u});
                mark_stage(ProfileStage::MoeSerialCombine);
                emit_barrier();
            }
        } else {
            // Bind [M, 8, 2304] BF16 per-slot output buffer at buffer(3) for atomic-free batched serial combine;
            // buffer(4)=0 signals Phase 1 quant inside MoeQuantizeArena3In (non-null = Phase 2 h_ff in-place quant).
            slot->argument_table.set_address(base_va + scratch_layout_.off_moe_slot_buf, 3);
            slot->argument_table.set_address(0, 4);
            slot->argument_table.set_address(base_va + scratch_layout_.off_act_int8_scales, 5);

            const bool use_a3_visit = plan.use_arena3_int8_mirror && v.is_nvfp4_experts;
            const KernelId hot_k = use_a3_visit
                                       ? KernelId::MoeHotNaInt8Mirror
                                       : (v.is_nvfp4_experts ? KernelId::MoeHotNaFp16Nvfp4 : KernelId::MoeHotNaMxfp8);
            const ProfileStage hot_stage = v.is_nvfp4_experts ? ProfileStage::MoeHotNvfp4 : ProfileStage::MoeHotLast4;
            // Pre-gather (or dedicated Arena 3 Phase 1 INT8 quant) Hot moe_in rows ONCE into dead moe_slot_buf
            dispatch_if_present(use_a3_visit ? KernelId::MoeQuantizeArena3In : KernelId::MoeGatherSortedIn,
                                {M * ModelConfig::top_k, 1, 1}, {128, 1, 1});
            mark_stage(hot_stage);
            emit_barrier();
            // Phase 1 (Gate+Up -> contiguous h_ff): Unified Split-N Cold+Med (cold_dispatch={n_cm,18,1}) + Hot (hot_dispatch={tiles*2,18,1})
            dispatch_indirect_if_present(KernelId::MoeMediumSimdGemm,
                                         va_moe_plan + offsetof(MoePlanHeader, cold_dispatch), {128, 1, 1});
            mark_stage(ProfileStage::MoeCold);
            dispatch_indirect_if_present(hot_k,
                                         va_moe_plan + offsetof(MoePlanHeader, hot_dispatch), {128, 1, 1});
            mark_stage(hot_stage);
            emit_barrier();
            const bool has_lora_moe = (lora_ != nullptr && lora_->has_moe_down(v.physical_layer_id));
            if (has_lora_moe) {
                dispatch_if_present(KernelId::LoraMoeDownBatchedProj, {M * ModelConfig::top_k, 1u, 1u}, {128u, 1u, 1u});
                mark_stage(ProfileStage::MoeSerialCombine);
                emit_barrier();
            }
            if (use_a3_visit) {
                // Arena 3 Phase 2: once-per-slot in-place INT8 pre-quant of Hot h_ff rows (Cold/Med rows untouched!)
                slot->argument_table.set_address(base_va + scratch_layout_.off_moe_h_ff, 4);
                dispatch_if_present(KernelId::MoeQuantizeArena3In, {M * ModelConfig::top_k, 1, 1}, {128, 1, 1});
                mark_stage(hot_stage);
                emit_barrier();
            }
            // Phase 2 (Down: h_ff -> moe_slot_buf): Unified Split-N Cold+Med (med_dispatch={n_cm,36,1}) + Hot (decode_c2b_dispatch={tiles,36,1})
            dispatch_indirect_if_present(KernelId::MoeMediumSimdGemm,
                                         va_moe_plan + offsetof(MoePlanHeader, med_dispatch), {128, 1, 1});
            mark_stage(ProfileStage::MoeMedium);
            dispatch_indirect_if_present(hot_k,
                                         va_moe_plan + offsetof(MoePlanHeader, decode_c2b_dispatch), {128, 1, 1});
            mark_stage(hot_stage);
            emit_barrier();
            dispatch_if_present(KernelId::MoeBatchedSerialCombine, {18u, (M + 3u) / 4u, 1u}, {128, 1, 1});
            mark_stage(ProfileStage::MoeSerialCombine);
            emit_barrier();
            if (has_lora_moe) {
                dispatch_if_present(KernelId::LoraMoeDownBatchedAdd, {M, 1u, 1u}, {256u, 1u, 1u});
                mark_stage(ProfileStage::MoeSerialCombine);
                emit_barrier();
            }
        }
        if (cap_router && cap_buf.valid()) {
            enc.barrier_stages(PipelineStage::Dispatch, PipelineStage::Blit, VisibilityOptions::Device);
            enc.copy_buffer(scratchpad_buf_, scratch_layout_.off_topk_indices,
                            cap_buf, off_cap_ridx + i * ridx_bytes_per_visit, ridx_bytes_per_visit);
            enc.copy_buffer(scratchpad_buf_, scratch_layout_.off_topk_weights,
                            cap_buf, off_cap_rw + i * rw_bytes_per_visit, rw_bytes_per_visit);
            enc.barrier_stages(PipelineStage::Blit, PipelineStage::Dispatch, VisibilityOptions::Device);
        }

        // Post-MoE mlp_sconv (fused into ResidualAddCommitMlp when single-tok/seq OR fuse_par_mlp_at) -> post-MLP residual commit + DSpark taps
        slot->argument_table.set_address(base_va + scratch_layout_.off_prelude_hidden, 3);
        if (!fuse_sconv_res && !fuse_par_mlp_at(i)) {
            dispatch_if_present(KernelId::SConvMlp, {36, parallel_sconv ? M : B_seq, 1}, {64, 1, 1});
            mark_stage(ProfileStage::SConvMlp);
            emit_barrier();
        }
        if (!(use_mc_res && (i + 1u == plan.visits.size()))) {
            if (use_mc_res && (i + 1u < plan.visits.size()) && plan.visits[i + 1u].has_controllers) {
                dispatch_if_present(KernelId::ResidualAddCommitMlp768, {36u, 1u, 1u}, {64u, 1u, 1u});
            } else {
                dispatch_if_present(use_res_mlp_768 ? KernelId::ResidualAddCommitMlp768 : KernelId::ResidualAddCommitMlp,
                                    {M, 1, 1}, {use_res_mlp_768 ? 768u : 256u, 1, 1});
            }
            mark_stage(ProfileStage::ResidualMlp);
            emit_barrier();
        }

        const bool is_core_pass_end =
            (v.stage == VisitStage::Core) && (v.physical_layer_id == ModelConfig::core_end - 1u);
        if ((cap_hidden || (cap_pass && is_core_pass_end)) && cap_buf.valid()) {
            // At end of Core passes 0..N-2, inkling_residual_add_commit_mlp saves true L17_out
            // into off_prev_pass_blocks slot 1 before resetting off_hidden_a back to prelude_hidden.
            const bool is_reset_pass_end = is_core_pass_end && (v.pass_idx + 1u < plan.num_passes);
            const size_t src_hidden_off = is_reset_pass_end
                ? (scratch_layout_.off_prev_pass_blocks + hidden_bytes_per_visit)
                : scratch_layout_.off_hidden_a;
            enc.barrier_stages(PipelineStage::Dispatch, PipelineStage::Blit, VisibilityOptions::Device);
            if (cap_hidden) {
                enc.copy_buffer(scratchpad_buf_, src_hidden_off,
                                cap_buf, off_cap_hidden + i * hidden_bytes_per_visit, hidden_bytes_per_visit);
            }
            if (cap_pass && is_core_pass_end && v.pass_idx < plan.num_passes) {
                enc.copy_buffer(scratchpad_buf_, src_hidden_off,
                                cap_buf, off_cap_pass_end + size_t(v.pass_idx) * hidden_bytes_per_visit,
                                hidden_bytes_per_visit);
            }
            enc.barrier_stages(PipelineStage::Blit, PipelineStage::Dispatch, VisibilityOptions::Device);
        }
    }

    // Final AttnRes output norm -> bfloat [B_log, 2304] + DSpark Tap Slot 3 (index 48) + 201,088-padded LM Head
    if (B_log > 0) {
        const GPUAddress va_visit_args_last =
            base_va + scratch_layout_.off_visit_args +
            static_cast<GPUAddress>(plan.visits.size() - 1) * sizeof(Ink5VisitArgs);
        slot->argument_table.set_address(cfg_.va_global_descriptor, 0);
        slot->argument_table.set_address(base_va + scratch_layout_.off_attn_res_blocks, 1);
        slot->argument_table.set_address(base_va + scratch_layout_.off_hidden_b, 2);
        slot->argument_table.set_address(base_va + scratch_layout_.off_dspark_taps, 3);
        slot->argument_table.set_address(va_logit_indices, 4);
        slot->argument_table.set_address(va_visit_args_last, 5);
        dispatch_if_present(KernelId::FinalNormAndTap, {B_log, 1, 1}, {256, 1, 1});
        mark_stage(ProfileStage::FinalNorm);
        emit_barrier();

        slot->argument_table.set_address(base_va + scratch_layout_.off_logits_fp32, 3);
        if (B_log >= 4u) {
            dispatch_if_present(is_turbo ? KernelId::LmHeadInt8G64NA : KernelId::LmHeadBf16NA,
                                {ModelConfig::padded_vocab_size / 64, (B_log + 63u) / 64u, 1}, {128, 1, 1});
        } else {
            dispatch_if_present(is_turbo ? KernelId::LmHeadInt8G64 : KernelId::LmHeadBf16,
                                {ModelConfig::padded_vocab_size / 128, B_log, 1}, {128, 1, 1});
        }
        mark_stage(ProfileStage::LmHead);
    }

    enc.write_timestamp(counter_heap_, ts_end, TimestampGranularity::Relaxed);
    enc.end_encoding();

    const auto t_submit_start = SteadyClock::now();
    struct FeedbackState {
        std::mutex mu;
        std::condition_variable cv;
        bool ready{false};
        std::atomic<double> gpu_ms{0.0};
        std::atomic<bool> has_error{false};
    };
    auto fb_state = std::make_shared<FeedbackState>();
    const uint64_t sig_val = ring_.end_and_submit(*queue_, *slot, [fb_state](const CommitFeedback& fb) {
        if (!fb.ok()) fb_state->has_error.store(true, std::memory_order_release);
        fb_state->gpu_ms.store(fb.gpu_duration_ms(), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(fb_state->mu);
            fb_state->ready = true;
        }
        fb_state->cv.notify_all();
    });
    cap_gpu_submitted = true;

    if (handoff_event && handoff_event->valid()) {
        queue_->signal_event(*handoff_event, handoff_signal_value);
    }

    if (!ring_.fence_event().wait_until_signaled(sig_val, 30000)) {
        return make_error(ErrorCode::Timeout, "TargetGraph GPU execution timed out");
    }
    const auto t_wait_done = SteadyClock::now();
    cap_gpu_done = true;
    if (fb_state->has_error.load(std::memory_order_acquire)) {
        return make_error(ErrorCode::RuntimeError, "TargetGraph GPU commit reported an error");
    }

    // Read back captured per-visit golden dump buffers on host
    if (cap_any && cap_buf.valid() && input.golden_dump != nullptr) {
        const auto* cap_cpu = static_cast<const uint8_t*>(cap_buf.contents());
        const size_t n_vis = plan.visits.size();
        if (cap_hidden) {
            input.golden_dump->visit_hidden_states.resize(n_vis);
            for (size_t i = 0; i < n_vis; ++i) {
                auto& dst = input.golden_dump->visit_hidden_states[i];
                dst.resize(size_t(M) * ModelConfig::d_model);
                std::memcpy(dst.data(), cap_cpu + off_cap_hidden + i * hidden_bytes_per_visit,
                            hidden_bytes_per_visit);
            }
        }
        if (cap_router) {
            input.golden_dump->visit_router_topk.resize(n_vis);
            input.golden_dump->visit_router_weights.resize(n_vis);
            for (size_t i = 0; i < n_vis; ++i) {
                auto& ids = input.golden_dump->visit_router_topk[i];
                ids.resize(size_t(M) * ModelConfig::top_k);
                std::memcpy(ids.data(), cap_cpu + off_cap_ridx + i * ridx_bytes_per_visit,
                            ridx_bytes_per_visit);
                auto& wts = input.golden_dump->visit_router_weights[i];
                wts.resize(size_t(M) * ModelConfig::top_k);
                std::memcpy(wts.data(), cap_cpu + off_cap_rw + i * rw_bytes_per_visit,
                            rw_bytes_per_visit);
            }
        }
        if (cap_pass) {
            input.golden_dump->core_pass_end_states.resize(plan.num_passes);
            for (uint32_t p = 0; p < plan.num_passes; ++p) {
                auto& dst = input.golden_dump->core_pass_end_states[p];
                dst.resize(size_t(M) * ModelConfig::d_model);
                std::memcpy(dst.data(), cap_cpu + off_cap_pass_end + size_t(p) * hidden_bytes_per_visit,
                            hidden_bytes_per_visit);
            }
        }
    }

    TargetStepResult res;
    res.logit_rows = B_log;
    res.logit_vocab_stride = ModelConfig::padded_vocab_size;
    res.va_logits_gpu = logits_buffer_va();
    res.va_dspark_taps = plan.capture_dspark_taps ? dspark_tap_buffer_va() : 0;
    res.completion_event_value = sig_val;

    const auto t_logits_start = do_prof ? SteadyClock::now() : SteadyClock::time_point{};
    if (B_log > 0) {
        const size_t total_floats = size_t(B_log) * ModelConfig::padded_vocab_size;
        res.logits.resize(total_floats);
        std::memcpy(res.logits.data(), base_cpu + scratch_layout_.off_logits_fp32, total_floats * sizeof(float));
        // Belt-and-suspenders host guard: enforce -inf for unmapped padding IDs >= 200,058
        for (uint32_t r = 0; r < B_log; ++r) {
            float* row = res.logits.data() + size_t(r) * ModelConfig::padded_vocab_size;
            for (uint32_t v = ModelConfig::real_vocab_end; v < ModelConfig::padded_vocab_size; ++v) {
                row[v] = -INFINITY;
            }
        }
    }
    const auto t_logits_done = do_prof ? SteadyClock::now() : SteadyClock::time_point{};

    // Telemetry & Roofline Computation
    // Always synchronize MTL4CommitFeedback before reading commit_gpu_ms / has_error:
    // MTL4CounterHeap Relaxed encoder timestamps can report partial/stale deltas on long
    // command buffers (>50ms), whereas MTL4CommitFeedback (GPUEndTime - GPUStartTime) is exact.
    {
        std::unique_lock<std::mutex> lk(fb_state->mu);
        fb_state->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return fb_state->ready; });
        if (fb_state->has_error.load(std::memory_order_acquire)) {
            return make_error(ErrorCode::RuntimeError, "TargetGraph GPU commit reported an error");
        }
    }
    res.telemetry.commit_gpu_ms = fb_state->gpu_ms.load(std::memory_order_acquire);
    if (res.telemetry.commit_gpu_ms > 1e-6) {
        res.telemetry.encoder_gpu_ms = 0.0;
    } else {
        auto dt_ms = counter_heap_.resolve_delta_ms(ts_start, ts_end);
        res.telemetry.encoder_gpu_ms = dt_ms ? *dt_ms : 0.0;
        if (res.telemetry.encoder_gpu_ms <= 1e-6) {
            res.telemetry.commit_gpu_ms =
                std::chrono::duration<double, std::milli>(t_wait_done - t_submit_start).count();
        }
    }

    if (do_prof) {
        TargetStageProfile step_prof{};
        step_prof.encoder_gpu_ms = res.telemetry.encoder_gpu_ms;
        step_prof.commit_gpu_ms = res.telemetry.commit_gpu_ms;
        step_prof.cpu_stage_meta_ms = std::chrono::duration<double, std::milli>(t_encode_start - t_wall_start).count();
        step_prof.cpu_encode_ms = std::chrono::duration<double, std::milli>(t_submit_start - t_encode_start).count();
        step_prof.cpu_submit_wait_ms = std::chrono::duration<double, std::milli>(t_wait_done - t_submit_start).count();
        step_prof.cpu_logits_copy_ms = std::chrono::duration<double, std::milli>(t_logits_done - t_logits_start).count();
        step_prof.wall_step_ms = std::chrono::duration<double, std::milli>(t_logits_done - t_wall_start).count();
        step_prof.dispatches = actual_dispatches;
        step_prof.barriers = actual_barriers;
        step_prof.steps_accumulated = 1;

        const size_t n_ts = sample_stages.size() + 1;
        auto ts_ns = profile_counter_heap_.resolve_timestamps_ns(0, n_ts);
        if (ts_ns && ts_ns->size() == n_ts) {
            uint64_t prev_valid = (*ts_ns)[0];
            for (size_t k = 0; k < sample_stages.size(); ++k) {
                const uint64_t t1 = (*ts_ns)[k + 1];
                const size_t si = static_cast<size_t>(sample_stages[k]);
                step_prof.stage_dispatches[si] += 1;
                if (t1 == 0) {
                    // Indirect dispatch with 0 threadgroups may leave timestamp invalidated (0).
                    continue;
                }
                if (prev_valid != 0 && t1 > prev_valid) {
                    const double ms = static_cast<double>(t1 - prev_valid) * 1e-6;
                    step_prof.stage_gpu_ms[si] += ms;
                    step_prof.total_stage_sum_ms += ms;
                }
                prev_valid = t1;
            }
        }
        input.stage_profile->accumulate(step_prof);
    }
    res.telemetry.num_visits_executed = plan.num_visits;
    res.telemetry.dispatches_encoded = actual_dispatches;
    res.telemetry.barriers_encoded = actual_barriers;
    res.telemetry.batch_tokens = M;
    res.telemetry.active_sequences = B_seq;
    res.telemetry.moe_regime = plan.moe_regime;
    res.telemetry.dspark_taps_captured = plan.capture_dspark_taps;
    res.telemetry.sconv_trace_captured = trace_sconv;
    res.telemetry.used_cascade_attention = plan.use_cascade_attention;
    res.telemetry.used_arena3_int8_mirror = plan.use_arena3_int8_mirror;
    res.telemetry.scratchpad_bytes_used = scratch_layout_.total_bytes;
    res.telemetry.estimated_dram_bytes = plan.estimated_dram_bytes;

    const double ref_ms = (res.telemetry.encoder_gpu_ms > 1e-6)
                              ? res.telemetry.encoder_gpu_ms
                              : res.telemetry.commit_gpu_ms;
    if (ref_ms > 1e-6) {
        const double sec = ref_ms * 1e-3;
        res.telemetry.achieved_dram_gbs = (static_cast<double>(plan.estimated_dram_bytes) / 1e9) / sec;
        res.telemetry.dram_roofline_pct = 100.0 * res.telemetry.achieved_dram_gbs / kM5MaxDramBandwidthGBs;
        // ~5.4B active params => ~10.8 GFLOPs per token at N=3
        const double active_flops = 10.8e9 * static_cast<double>(M) *
                                    (static_cast<double>(plan.num_visits) / ModelConfig::n_visits);
        const double achieved_tflops = (active_flops / 1e12) / sec;
        const double peak_tflops = plan.use_arena3_int8_mirror ? kM5MaxInt8Tops : kM5MaxFp16Tflops;
        res.telemetry.compute_roofline_pct = 100.0 * achieved_tflops / peak_tflops;
    }

    // Capture varloop oscillation cosine if golden_dump captured core pass end states
    if (input.golden_dump && input.golden_dump->capture_pass_end_states &&
        input.golden_dump->core_pass_end_states.size() >= 2) {
        const auto& states = input.golden_dump->core_pass_end_states;
        res.telemetry.varloop_last_pass_cosine =
            compute_cosine_similarity(states[states.size() - 2], states[states.size() - 1]);
    }

    return res;
}

} // namespace octoling
