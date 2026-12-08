#include "octoling/target_graph.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <future>
#include <sstream>
#include <unordered_set>

namespace octoling {

namespace {

constexpr std::array<KernelSpec, static_cast<size_t>(KernelId::Count)> kKernelSpecs = {{
    // --- Safe Library (MTLMathModeSafe, Precise, SAFE_MATH_BUILD=1, FP_CONTRACT OFF) ---
    {KernelId::EmbedLookupNorm,          "inkling_embed_lookup_norm",           true,  {0, 0, 0}},
    {KernelId::AttnResReduce1In,         "inkling_attn_res_1in",                true,  {0, 0, 0}},
    {KernelId::AttnResReduce3In,         "inkling_attn_res_3in",                true,  {0, 0, 0}},
    {KernelId::PassGate3In,              "inkling_pass_gate_3in",               true,  {0, 0, 0}},
    {KernelId::PassGateMlp,              "inkling_pass_gate_mlp",               true,  {0, 0, 0}},
    {KernelId::PassGatePrep3In,          "inkling_pass_gate_prep_3in",          true,  {0, 0, 0}},
    {KernelId::PassGateDown,             "inkling_pass_gate_down",              true,  {0, 0, 0}},
    {KernelId::PassGateUp,               "inkling_pass_gate_up",                true,  {0, 0, 0}},
    {KernelId::PassGateDownNA,           "inkling_pass_gate_down_na",           true,  {128, 1, 1}},
    {KernelId::PassGateUpNA,             "inkling_pass_gate_up_na",             true,  {128, 1, 1}},
    {KernelId::PassGateNorm,             "inkling_pass_gate_norm",              true,  {0, 0, 0}},
    {KernelId::PassGateNorm768,          "inkling_pass_gate_norm_768",          true,  {0, 0, 0}},
    {KernelId::SConvAttn,                "inkling_sconv_attn",                  true,  {0, 0, 0}},
    {KernelId::SConvMlp,                 "inkling_sconv_mlp",                   true,  {0, 0, 0}},
    {KernelId::SConvKVStaticValueNorm,   "inkling_sconv_kv_static_vnorm",       true,  {0, 0, 0}},
    {KernelId::SConvKVDynamicValueNorm,  "inkling_sconv_kv_dynamic_vnorm",      true,  {0, 0, 0}},
    {KernelId::RelPosClipAndSink,        "inkling_relpos_clip_sink",            true,  {0, 0, 0}},
    {KernelId::RelPosClipSinkNA,         "inkling_relpos_clip_sink_na",         true,  {128, 1, 1}},
    {KernelId::AttnSwaDecode40TG,        "inkling_attn_swa_decode_40tg",        true,  {0, 0, 0}},
    {KernelId::AttnGlobalSplitK,         "inkling_attn_global_splitk",          true,  {0, 0, 0}},
    {KernelId::AttnFlashPrefillNA,       "inkling_attn_flash_prefill_na",       true,  {128, 1, 1}},
    {KernelId::AttnStageKvHalf,          "inkling_attn_stage_kv_half",          true,  {0, 0, 0}},
    {KernelId::AttnFlashPrefillStagedNA, "inkling_attn_flash_prefill_staged_na", true, {128, 1, 1}},
    {KernelId::AttnCascadeMultiAgentNA,  "inkling_attn_cascade_na",             true,  {128, 1, 1}},
    {KernelId::AttnSinkReduceAndGate,    "inkling_attn_sink_reduce_gate",       true,  {0, 0, 0}},
    {KernelId::ResidualAddCommitAttn,    "inkling_residual_add_commit_attn",    true,  {0, 0, 0}},
    {KernelId::ResidualAddCommitAttn768, "inkling_residual_add_commit_attn_768",true,  {0, 0, 0}},
    {KernelId::ResidualAddCommitMlp,     "inkling_residual_add_commit_mlp",     true,  {0, 0, 0}},
    {KernelId::ResidualAddCommitMlp768,  "inkling_residual_add_commit_mlp_768", true,  {0, 0, 0}},
    {KernelId::RouterTop8,               "inkling_router_top8",                 true,  {0, 0, 0}},
    {KernelId::RouterTop8NA,             "inkling_router_top8_na",              true,  {128, 1, 1}},
    {KernelId::MoeBuildPlan,             "inkling_moe_build_plan",              true,  {0, 0, 0}},
    {KernelId::FinalNormAndTap,          "inkling_final_norm_tap",              true,  {0, 0, 0}},

    // --- GEMM / Relaxed Library (MTLMathModeRelaxed, Fast) ---
    {KernelId::QkvgDecodeBf16,           "inkling_qkvg_decode_bf16",            false, {0, 0, 0}},
    {KernelId::QkvgDecodeInt8G64,        "inkling_qkvg_decode_int8g64",         false, {0, 0, 0}},
    {KernelId::DenseGemmFp16NA,          "inkling_dense_gemm_fp16_na",          false, {128, 1, 1}},
    {KernelId::DenseGemmInt8G64NA,       "inkling_dense_gemm_int8g64_na",       false, {128, 1, 1}},
    {KernelId::DenseGemmFp16SmallNA,     "inkling_dense_gemm_fp16_small_na",    false, {128, 1, 1}},
    {KernelId::DenseGemmInt8G64SmallNA,  "inkling_dense_gemm_int8g64_small_na", false, {128, 1, 1}},
    {KernelId::DenseDequantInt8G64,      "inkling_dense_dequant_int8g64",       false, {0, 0, 0}},
    {KernelId::WoDecodeBf16,             "inkling_wo_decode_bf16",              false, {0, 0, 0}},
    {KernelId::WoDecodeInt8G64,          "inkling_wo_decode_int8g64",           false, {0, 0, 0}},
    {KernelId::LmHeadBf16,               "inkling_lm_head_bf16",                false, {0, 0, 0}},
    {KernelId::LmHeadInt8G64,            "inkling_lm_head_int8g64",             false, {0, 0, 0}},
    {KernelId::LmHeadBf16NA,             "inkling_lm_head_bf16_na",             false, {128, 1, 1}},
    {KernelId::LmHeadInt8G64NA,          "inkling_lm_head_int8g64_na",          false, {128, 1, 1}},

    {KernelId::MoeDecodeC2aNvfp4,        "inkling_moe_decode_c2a_nvfp4",        false, {0, 0, 0}},
    {KernelId::MoeDecodeC2aMxfp8,        "inkling_moe_decode_c2a_mxfp8",        false, {0, 0, 0}},
    {KernelId::MoeDecodeC2aInt8G64,      "inkling_moe_decode_c2a_int8g64",      false, {0, 0, 0}},
    {KernelId::MoeDecodeC2bCombineNvfp4, "inkling_moe_decode_c2b_nvfp4",        false, {0, 0, 0}},
    {KernelId::MoeDecodeC2bCombineMxfp8, "inkling_moe_decode_c2b_mxfp8",        false, {0, 0, 0}},
    {KernelId::MoeDecodeC2bCombineInt8G64,"inkling_moe_decode_c2b_int8g64",     false, {0, 0, 0}},

    {KernelId::MoeGatherSortedIn,        "inkling_moe_gather_sorted_in",        false, {0, 0, 0}},
    {KernelId::MoeQuantizeArena3In,      "inkling_moe_quantize_arena3_in",      false, {0, 0, 0}},
    {KernelId::MoeColdTgemSwiglu,        "inkling_moe_cold_tgem_swiglu",        false, {0, 0, 0}},
    {KernelId::MoeMediumSimdGemm,        "inkling_moe_medium_simd_gemm",        false, {0, 0, 0}},
    {KernelId::MoeHotNaFp16Nvfp4,        "inkling_moe_hot_na_fp16_nvfp4",       false, {128, 1, 1}},
    {KernelId::MoeHotNaMxfp8,            "inkling_moe_hot_na_mxfp8",            false, {128, 1, 1}},
    {KernelId::MoeHotNaInt8Mirror,       "inkling_moe_hot_na_int8_mirror",      false, {128, 1, 1}},
    {KernelId::MoeBatchedSerialCombine,  "inkling_moe_batched_serial_combine",  false, {0, 0, 0}},

    {KernelId::DSparkTapFuse,            "inkling_dspark_tap_fuse",             false, {0, 0, 0}},
    {KernelId::DSparkQkvCtx,             "inkling_dspark_qkv_ctx",              false, {0, 0, 0}},
    {KernelId::DSparkAttn,               "inkling_dspark_attn",                 false, {0, 0, 0}},
    {KernelId::DSparkMlp,                "inkling_dspark_mlp",                  false, {0, 0, 0}},
    {KernelId::DSparkMarkovRnnStep,      "inkling_dspark_markov_rnn_step",      false, {0, 0, 0}},
    {KernelId::DSparkTop32kHeadW4,       "inkling_dspark_top32k_head_w4",       false, {0, 0, 0}},
    {KernelId::DSparkFull201kHead,       "inkling_dspark_full201k_head",        false, {0, 0, 0}},

    // --- Runtime GGUF LoRA Adapter (Safe Library, 6th parallel compile unit) ---
    {KernelId::LoraEmbedLookupNorm,      "inkling_lora_embed_lookup_norm",      true,  {0, 0, 0}},
    {KernelId::LoraWoAdd,                "inkling_lora_wo_add",                 true,  {0, 0, 0}},
    {KernelId::LoraMoeDownDecodeAdd,     "inkling_lora_moe_down_decode_add",    true,  {0, 0, 0}},
    {KernelId::LoraMoeDownBatchedProj,   "inkling_lora_moe_down_batched_proj",  true,  {0, 0, 0}},
    {KernelId::LoraMoeDownBatchedAdd,    "inkling_lora_moe_down_batched_add",   true,  {0, 0, 0}},
}};

static_assert(kKernelSpecs.size() == static_cast<size_t>(KernelId::Count));

// -----------------------------------------------------------------------------
// Recursive Local #include "..." Preprocessor for Runtime MTL4Compiler
// Resolves relative paths against current_dir, shaders/, include/, and root.
// Preserves system <...> includes (<metal_stdlib>, <metal_tensor>, MPP).
// -----------------------------------------------------------------------------
bool parse_local_include(std::string_view line, std::string& out_inc) {
    size_t i = 0;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || line[i] != '#') return false;
    ++i;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (line.substr(i, 7) != "include") return false;
    i += 7;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || line[i] != '"') return false;
    ++i;
    const size_t start = i;
    while (i < line.size() && line[i] != '"') ++i;
    if (i >= line.size()) return false;
    out_inc = std::string(line.substr(start, i - start));
    return true;
}

bool is_pragma_once(std::string_view line) {
    size_t i = 0;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || line[i] != '#') return false;
    ++i;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (line.substr(i, 6) != "pragma") return false;
    i += 6;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (line.substr(i, 4) != "once") return false;
    i += 4;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    return i == line.size() || line.substr(i, 2) == "//";
}

std::filesystem::path resolve_include_path(
    const std::string& inc,
    const std::filesystem::path& current_dir,
    const std::vector<std::filesystem::path>& search_dirs)
{
    std::error_code ec;
    auto cand = current_dir / inc;
    if (std::filesystem::exists(cand, ec)) {
        return std::filesystem::weakly_canonical(cand, ec);
    }
    for (const auto& dir : search_dirs) {
        cand = dir / inc;
        if (std::filesystem::exists(cand, ec)) {
            return std::filesystem::weakly_canonical(cand, ec);
        }
    }
    return {};
}

Status preprocess_file_recursive(
    const std::filesystem::path& file_path,
    const std::vector<std::filesystem::path>& search_dirs,
    std::unordered_set<std::string>& pragma_once_files,
    std::vector<std::string>& include_stack,
    std::ostringstream& out)
{
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(file_path, ec);
    const std::string key = canon.string();

    if (pragma_once_files.contains(key)) {
        return {};
    }
    if (std::find(include_stack.begin(), include_stack.end(), key) != include_stack.end()) {
        return make_error(ErrorCode::CompileError, "Circular #include detected: " + key);
    }

    std::ifstream ifs(canon, std::ios::in | std::ios::binary);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to open Metal source/header: " + key);
    }

    include_stack.push_back(key);
    out << "// --- begin: " << canon.filename().string() << " ---\n";

    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (is_pragma_once(line)) {
            pragma_once_files.insert(key);
            continue;
        }
        std::string inc;
        if (parse_local_include(line, inc)) {
            auto resolved = resolve_include_path(inc, canon.parent_path(), search_dirs);
            if (resolved.empty()) {
                include_stack.pop_back();
                return make_error(ErrorCode::NotFound,
                                  "Unresolved local #include \"" + inc + "\" from " + key);
            }
            auto st = preprocess_file_recursive(resolved, search_dirs, pragma_once_files, include_stack, out);
            if (!st) {
                include_stack.pop_back();
                return st;
            }
            continue;
        }
        out << line << '\n';
    }

    out << "// --- end: " << canon.filename().string() << " ---\n";
    include_stack.pop_back();
    return {};
}

Result<std::string> assemble_unit_sources(
    const std::vector<std::filesystem::path>& files,
    const std::vector<std::filesystem::path>& search_dirs,
    bool allow_partial)
{
    std::unordered_set<std::string> pragma_once_files;
    std::vector<std::string> stack;
    std::ostringstream out;
    size_t loaded = 0;

    for (const auto& f : files) {
        std::error_code ec;
        if (!std::filesystem::exists(f, ec)) {
            if (allow_partial) continue;
            return make_error(ErrorCode::NotFound, "Required Metal shader file missing: " + f.string());
        }
        auto st = preprocess_file_recursive(f, search_dirs, pragma_once_files, stack, out);
        if (!st) return std::unexpected(st.error());
        ++loaded;
    }

    if (loaded == 0) {
        return make_error(ErrorCode::NotFound, "No Metal shader files found to compile");
    }
    return out.str();
}

struct CompiledUnitResult {
    ShaderCompiler compiler;
    ShaderLibrary lib;
    LanguageVersion msl_version = LanguageVersion::MSL_4_0;
    bool is_safe = false;
    std::vector<std::pair<size_t, ComputePipeline>> pipelines;
};

template <typename UnitT>
Result<CompiledUnitResult> compile_single_unit(
    Metal4Device& device,
    const UnitT& unit,
    const PipelineRegistryConfig& cfg)
{
    CompilerConfig ccfg;
    ccfg.label = "octoling_pipeline_registry_" + unit.name;
    ccfg.archive_cache_dir = cfg.archive_cache_dir;
    ccfg.enable_binary_serialization = !cfg.archive_cache_dir.empty();

    auto comp_res = device.create_compiler(ccfg);
    if (!comp_res) return std::unexpected(comp_res.error());

    // All precision profiles (exact, turbo-safe, Arena 3) dispatch at runtime via descriptors,
    // so preprocessor macros stay profile-invariant and every .mtl4archive is shared 1x across all models.
    ShaderLibraryOptions opts = unit.is_safe
        ? ShaderLibraryOptions::safe_defaults(unit.name)
        : ShaderLibraryOptions::gemm_defaults(unit.name);

    std::string src_buf;
    std::string_view compile_src = unit.source;
    if (unit.is_safe) {
        src_buf.reserve(unit.source.size() + 40);
        src_buf.append("#pragma STDC FP_CONTRACT OFF\n");
        src_buf.append(unit.source);
        compile_src = src_buf;
    }

    auto lib_res = comp_res->compile_source(compile_src, opts);
    if (!lib_res) return std::unexpected(lib_res.error());

    std::unordered_set<std::string> fn_set;
    for (const auto& fn : lib_res->function_names()) {
        fn_set.insert(fn);
    }

    CompiledUnitResult out;
    out.msl_version = lib_res->effective_language_version();
    out.is_safe = unit.is_safe;

    for (size_t i = 0; i < kKernelSpecs.size(); ++i) {
        const auto& spec = kKernelSpecs[i];
        if (spec.is_safe_library != unit.is_safe) continue;
        if (!fn_set.contains(spec.function_name)) continue;

        PipelineOptions popts;
        popts.label = spec.function_name;
        popts.required_threads_per_threadgroup = spec.required_tg;
        popts.tg_size_multiple_of_exec_width = true;

        auto pso = comp_res->build_pipeline(*lib_res, spec.function_name, popts);
        if (!pso) {
            return make_error(ErrorCode::PipelineError,
                              "PipelineRegistry failed building '" + std::string(spec.function_name) +
                                  "': " + pso.error().message);
        }
        out.pipelines.emplace_back(i, std::move(*pso));
    }

    if (!cfg.archive_cache_dir.empty() && lib_res->valid()) {
        std::error_code ec;
        const auto p = cfg.archive_cache_dir / (lib_res->cache_key() + ".mtl4archive");
        if (!std::filesystem::exists(p, ec)) {
            (void)comp_res->flush_archive_for_library(*lib_res);
        }
    }

    out.compiler = std::move(*comp_res);
    out.lib = std::move(*lib_res);
    return out;
}

} // namespace

Result<PipelineRegistry> PipelineRegistry::compile_units_parallel(
    Metal4Device& device,
    const std::vector<ShaderUnitSpec>& units,
    const PipelineRegistryConfig& cfg)
{
    if (!cfg.archive_cache_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cfg.archive_cache_dir, ec);
    }

    std::vector<std::future<Result<CompiledUnitResult>>> futs;
    std::vector<Result<CompiledUnitResult>> results;
    if (units.size() > 1) {
        futs.reserve(units.size());
        for (const auto& u : units) {
            futs.push_back(std::async(std::launch::async, [&device, &u, &cfg]() {
                return compile_single_unit(device, u, cfg);
            }));
        }
        results.reserve(units.size());
        for (auto& f : futs) {
            results.push_back(f.get());
        }
    } else {
        for (const auto& u : units) {
            results.push_back(compile_single_unit(device, u, cfg));
        }
    }

    for (const auto& r : results) {
        if (!r) return std::unexpected(r.error());
    }

    PipelineRegistry reg;
    reg.compilers_.reserve(results.size());
    reg.libs_.reserve(results.size());
    bool have_safe = false;
    bool have_gemm = false;

    for (auto& r : results) {
        auto& u = *r;
        if (u.is_safe) {
            if (!have_safe || u.msl_version == LanguageVersion::MSL_4_0) {
                reg.safe_msl_version_ = u.msl_version;
            }
            have_safe = true;
        } else {
            if (!have_gemm || u.msl_version == LanguageVersion::MSL_4_0) {
                reg.gemm_msl_version_ = u.msl_version;
            }
            have_gemm = true;
        }
        for (auto& [idx, pso] : u.pipelines) {
            reg.pipelines_[idx] = std::move(pso);
        }
        reg.compilers_.push_back(std::move(u.compiler));
        reg.libs_.push_back(std::move(u.lib));
    }

    for (size_t i = 0; i < kKernelSpecs.size(); ++i) {
        if (!reg.pipelines_[i].valid()) {
            reg.missing_kernels_.emplace_back(kKernelSpecs[i].function_name);
        }
    }

    if (!cfg.allow_partial_shaders && !reg.missing_kernels_.empty()) {
        return make_error(ErrorCode::NotFound,
                          "Missing " + std::to_string(reg.missing_kernels_.size()) +
                              " required Metal kernels (first missing: " + reg.missing_kernels_.front() + ")");
    }

    return reg;
}

const KernelSpec& kernel_spec(KernelId id) noexcept {
    const size_t idx = static_cast<size_t>(id);
    if (idx >= kKernelSpecs.size()) {
        return kKernelSpecs[0];
    }
    return kKernelSpecs[idx];
}

const ComputePipeline* PipelineRegistry::find(KernelId id) const noexcept {
    const size_t idx = static_cast<size_t>(id);
    if (idx >= pipelines_.size()) return nullptr;
    return pipelines_[idx].valid() ? &pipelines_[idx] : nullptr;
}

size_t PipelineRegistry::compiled_count() const noexcept {
    size_t n = 0;
    for (const auto& p : pipelines_) {
        if (p.valid()) ++n;
    }
    return n;
}

Result<PipelineRegistry> PipelineRegistry::compile_from_directory(
    Metal4Device& device,
    const PipelineRegistryConfig& cfg)
{
    const std::filesystem::path root = cfg.shader_root;
    const std::filesystem::path project_root = root.has_parent_path() ? root.parent_path() : std::filesystem::path(".");
    std::vector<std::filesystem::path> search_dirs = {
        root,
        root / "common",
        project_root / "include",
        project_root,
        std::filesystem::path("include"),
        std::filesystem::path("shaders"),
    };

    struct FileUnit {
        const char* name;
        std::filesystem::path path;
        bool is_safe;
    };
    const std::array<FileUnit, 6> file_units = {{
        {"inkling_safe",   root / "safe" / "inkling_safe.metal",       true},
        {"inkling_attn",   root / "attention" / "inkling_attn.metal",  true},
        {"inkling_lora",   root / "lora" / "inkling_lora.metal",       true},
        {"inkling_dense",  root / "gemm" / "inkling_dense.metal",      false},
        {"inkling_moe",    root / "gemm" / "inkling_moe.metal",        false},
        {"inkling_dspark", root / "gemm" / "inkling_dspark.metal",     false},
    }};

    std::vector<ShaderUnitSpec> units;
    units.reserve(file_units.size());
    for (const auto& fu : file_units) {
        std::error_code ec;
        if (!std::filesystem::exists(fu.path, ec)) {
            if (cfg.allow_partial_shaders) continue;
            return make_error(ErrorCode::NotFound, "Required Metal shader file missing: " + fu.path.string());
        }
        auto src = assemble_unit_sources({fu.path}, search_dirs, cfg.allow_partial_shaders);
        if (!src) return std::unexpected(src.error());
        units.push_back({fu.name, std::move(*src), fu.is_safe});
    }

    if (units.empty()) {
        return make_error(ErrorCode::NotFound, "No Metal shader files found to compile");
    }

    return compile_units_parallel(device, units, cfg);
}

Result<PipelineRegistry> PipelineRegistry::compile_from_sources(
    Metal4Device& device,
    std::string_view safe_source,
    std::string_view gemm_source,
    const PipelineRegistryConfig& cfg)
{
    std::vector<ShaderUnitSpec> units;
    if (!safe_source.empty()) {
        units.push_back({"inkling_safe", std::string(safe_source), true});
    }
    if (!gemm_source.empty()) {
        units.push_back({"inkling_gemm", std::string(gemm_source), false});
    }
    return compile_units_parallel(device, units, cfg);
}

} // namespace octoling
