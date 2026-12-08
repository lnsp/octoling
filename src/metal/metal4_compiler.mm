#include "hal_internal.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace octoling {

// -----------------------------------------------------------------------------
// Deterministic Binary Archive Cache Key
// -----------------------------------------------------------------------------
std::string compute_shader_cache_key(
    std::string_view source,
    const ShaderLibraryOptions& opts,
    std::string_view architecture_name)
{
    uint64_t h = fnv1a_64("octoling.mtl4archive.v1");
    h = fnv1a_64("|name=", h);
    h = fnv1a_64(opts.name, h);
    h = fnv1a_64("|arch=", h);
    h = fnv1a_64(architecture_name, h);
    h = fnv1a_64("|mm=", h);
    const char mm_char = static_cast<char>('0' + static_cast<int>(opts.math_mode));
    h = fnv1a_64(std::string_view(&mm_char, 1), h);
    h = fnv1a_64("|lv=", h);
    const char lv_char = static_cast<char>('0' + static_cast<int>(opts.language_version));
    h = fnv1a_64(std::string_view(&lv_char, 1), h);
    h = fnv1a_64(opts.precise_fp_functions ? "|fp=precise" : "|fp=fast", h);
    h = fnv1a_64(opts.preserve_invariance ? "|inv=1" : "|inv=0", h);

    auto macros = opts.preprocessor_macros;
    std::sort(macros.begin(), macros.end());
    for (const auto& [k, v] : macros) {
        h = fnv1a_64("|D:", h);
        h = fnv1a_64(k, h);
        h = fnv1a_64("=", h);
        h = fnv1a_64(v, h);
    }

    h = fnv1a_64("|src=", h);
    h = fnv1a_64(source, h);

    std::string prefix = opts.name.empty() ? "shader" : opts.name;
    for (char& ch : prefix) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        if (!ok) ch = '_';
    }
    return prefix + "_" + format_hex64(h);
}

// -----------------------------------------------------------------------------
// ShaderLibrary
// -----------------------------------------------------------------------------
ShaderLibrary::ShaderLibrary() noexcept = default;
ShaderLibrary::ShaderLibrary(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ShaderLibrary::~ShaderLibrary() = default;
ShaderLibrary::ShaderLibrary(ShaderLibrary&&) noexcept = default;
ShaderLibrary& ShaderLibrary::operator=(ShaderLibrary&&) noexcept = default;

bool ShaderLibrary::valid() const noexcept {
    return impl_ && impl_->library != nil;
}

std::string ShaderLibrary::name() const {
    return valid() ? impl_->name : std::string{};
}

std::string ShaderLibrary::cache_key() const {
    return valid() ? impl_->cache_key : std::string{};
}

LanguageVersion ShaderLibrary::effective_language_version() const noexcept {
    return valid() ? impl_->effective_version : LanguageVersion::MSL_4_0;
}

MathMode ShaderLibrary::math_mode() const noexcept {
    return valid() ? impl_->math_mode : MathMode::Safe;
}

std::vector<std::string> ShaderLibrary::function_names() const {
    std::vector<std::string> out;
    if (!valid()) return out;
    @autoreleasepool {
        NSArray<NSString*>* names = impl_->library.functionNames;
        out.reserve(names.count);
        for (NSString* n in names) {
            out.push_back(from_nsstring(n));
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// ComputePipeline
// -----------------------------------------------------------------------------
ComputePipeline::ComputePipeline() noexcept = default;
ComputePipeline::ComputePipeline(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ComputePipeline::~ComputePipeline() = default;
ComputePipeline::ComputePipeline(ComputePipeline&&) noexcept = default;
ComputePipeline& ComputePipeline::operator=(ComputePipeline&&) noexcept = default;

bool ComputePipeline::valid() const noexcept {
    return impl_ && impl_->pso != nil;
}

uint32_t ComputePipeline::thread_execution_width() const noexcept {
    return valid() ? static_cast<uint32_t>(impl_->pso.threadExecutionWidth) : 0;
}

uint32_t ComputePipeline::max_total_threads_per_threadgroup() const noexcept {
    return valid() ? static_cast<uint32_t>(impl_->pso.maxTotalThreadsPerThreadgroup) : 0;
}

size_t ComputePipeline::static_threadgroup_memory_length() const noexcept {
    return valid() ? static_cast<size_t>(impl_->pso.staticThreadgroupMemoryLength) : 0;
}

std::string ComputePipeline::label() const {
    return valid() ? impl_->label : std::string{};
}

// -----------------------------------------------------------------------------
// ShaderCompiler
// -----------------------------------------------------------------------------
ShaderCompiler::ShaderCompiler() noexcept = default;
ShaderCompiler::ShaderCompiler(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ShaderCompiler::~ShaderCompiler() = default;
ShaderCompiler::ShaderCompiler(ShaderCompiler&&) noexcept = default;
ShaderCompiler& ShaderCompiler::operator=(ShaderCompiler&&) noexcept = default;

bool ShaderCompiler::valid() const noexcept {
    return impl_ && impl_->compiler != nil;
}

Result<ShaderCompiler> Metal4Device::create_compiler(const CompilerConfig& cfg) {
    if (!valid()) {
        return make_error(ErrorCode::DeviceUnavailable, "Metal4Device is not valid");
    }
    @autoreleasepool {
        auto cimpl = std::make_unique<ShaderCompiler::Impl>();
        cimpl->device = impl_->device;
        cimpl->architecture_name = impl_->info.architecture_name;
        cimpl->archive_cache_dir = cfg.archive_cache_dir;

        MTL4CompilerDescriptor* comp_desc = [MTL4CompilerDescriptor new];
        if (!cfg.label.empty()) {
            comp_desc.label = to_nsstring(cfg.label);
        }
        if (cfg.enable_binary_serialization) {
            MTL4PipelineDataSetSerializerDescriptor* ser_desc = [MTL4PipelineDataSetSerializerDescriptor new];
            ser_desc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
            cimpl->serializer = [impl_->device newPipelineDataSetSerializerWithDescriptor:ser_desc];
            if (!cimpl->serializer) {
                return make_error(ErrorCode::CompileError,
                                  "newPipelineDataSetSerializerWithDescriptor returned nil");
            }
            comp_desc.pipelineDataSetSerializer = cimpl->serializer;
        }

        NSError* err = nil;
        cimpl->compiler = [impl_->device newCompilerWithDescriptor:comp_desc error:&err];
        if (!cimpl->compiler) {
            return make_error(ErrorCode::CompileError,
                              format_nserror(err, "newCompilerWithDescriptor failed"));
        }
        return ShaderCompiler(std::move(cimpl));
    }
}

namespace {

MTLCompileOptions* build_compile_options(const ShaderLibraryOptions& opts, LanguageVersion ver) {
    MTLCompileOptions* mtl_opts = [MTLCompileOptions new];
    mtl_opts.languageVersion = to_mtl_language_version(ver);
    mtl_opts.mathMode = to_mtl_math_mode(opts.math_mode);
    mtl_opts.mathFloatingPointFunctions = opts.precise_fp_functions
                                              ? MTLMathFloatingPointFunctionsPrecise
                                              : MTLMathFloatingPointFunctionsFast;
    mtl_opts.preserveInvariance = opts.preserve_invariance ? YES : NO;

    if (!opts.preprocessor_macros.empty()) {
        NSMutableDictionary<NSString*, NSObject*>* macros =
            [NSMutableDictionary dictionaryWithCapacity:opts.preprocessor_macros.size()];
        for (const auto& [k, v] : opts.preprocessor_macros) {
            macros[to_nsstring(k)] = to_nsstring(v);
        }
        mtl_opts.preprocessorMacros = macros;
    }
    return mtl_opts;
}

} // namespace

Result<ShaderLibrary> ShaderCompiler::compile_source(
    std::string_view source,
    const ShaderLibraryOptions& opts)
{
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "ShaderCompiler is not valid");
    }
    if (source.empty()) {
        return make_error(ErrorCode::InvalidArgument, "Shader source is empty");
    }
    @autoreleasepool {
        NSString* ns_source = to_nsstring(source);
        NSString* ns_name = to_nsstring(opts.name.empty() ? "octoling_lib" : opts.name);

        LanguageVersion effective_ver = opts.language_version;
        NSError* err = nil;
        id<MTLLibrary> lib = nil;

        auto attempt = [&](LanguageVersion ver) -> id<MTLLibrary> {
            MTL4LibraryDescriptor* desc = [MTL4LibraryDescriptor new];
            desc.name = ns_name;
            desc.source = ns_source;
            desc.options = build_compile_options(opts, ver);
            err = nil;
            return [impl_->compiler newLibraryWithDescriptor:desc error:&err];
        };

        lib = attempt(effective_ver);
        if (!lib && effective_ver == LanguageVersion::MSL_4_1 && opts.fallback_to_msl_4_0) {
            NSError* first_err = err;
            effective_ver = LanguageVersion::MSL_4_0;
            lib = attempt(effective_ver);
            if (!lib) {
                return make_error(ErrorCode::CompileError,
                                  "MSL 4.1 compile failed (" + format_nserror(first_err, "unknown") +
                                      "); MSL 4.0 fallback also failed (" + format_nserror(err, "unknown") + ")");
            }
        }
        if (!lib) {
            return make_error(ErrorCode::CompileError,
                              format_nserror(err, "MTL4Compiler newLibraryWithDescriptor failed"));
        }

        ShaderLibraryOptions effective_opts = opts;
        effective_opts.language_version = effective_ver;
        std::string cache_key = compute_shader_cache_key(source, effective_opts, impl_->architecture_name);

        // Preload disk archive for this cache key if present
        if (!impl_->archive_cache_dir.empty()) {
            std::filesystem::path archive_path = impl_->archive_cache_dir / (cache_key + ".mtl4archive");
            std::error_code ec;
            if (std::filesystem::exists(archive_path, ec)) {
                NSURL* url = [NSURL fileURLWithPath:to_nsstring(archive_path.string())];
                NSError* arch_err = nil;
                id<MTL4Archive> archive = [impl_->device newArchiveWithURL:url error:&arch_err];
                if (archive) {
                    std::lock_guard<std::mutex> lock(impl_->archive_mu);
                    impl_->loaded_archives[cache_key] = archive;
                }
            }
        }

        auto limpl = std::make_unique<ShaderLibrary::Impl>();
        limpl->library = lib;
        limpl->name = opts.name.empty() ? "octoling_lib" : opts.name;
        limpl->cache_key = std::move(cache_key);
        limpl->effective_version = effective_ver;
        limpl->math_mode = opts.math_mode;
        return ShaderLibrary(std::move(limpl));
    }
}

Result<ShaderLibrary> ShaderCompiler::compile_file(
    const std::filesystem::path& path,
    const ShaderLibraryOptions& opts)
{
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to open shader source file: " + path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    ShaderLibraryOptions file_opts = opts;
    if (file_opts.name.empty()) {
        file_opts.name = path.stem().string();
    }
    return compile_source(ss.str(), file_opts);
}

Result<ComputePipeline> ShaderCompiler::build_pipeline(
    const ShaderLibrary& library,
    std::string_view function_name,
    const PipelineOptions& opts)
{
    if (!valid() || !library.valid()) {
        return make_error(ErrorCode::InvalidArgument, "ShaderCompiler or ShaderLibrary is invalid");
    }
    if (function_name.empty()) {
        return make_error(ErrorCode::InvalidArgument, "function_name must be non-empty");
    }
    @autoreleasepool {
        MTL4LibraryFunctionDescriptor* fn_desc = [MTL4LibraryFunctionDescriptor new];
        fn_desc.library = library.impl()->library;
        fn_desc.name = to_nsstring(function_name);

        MTL4ComputePipelineDescriptor* pipe_desc = [MTL4ComputePipelineDescriptor new];
        std::string label = opts.label.empty() ? std::string(function_name) : opts.label;
        pipe_desc.label = to_nsstring(label);
        pipe_desc.computeFunctionDescriptor = fn_desc;
        pipe_desc.threadGroupSizeIsMultipleOfThreadExecutionWidth =
            opts.tg_size_multiple_of_exec_width ? YES : NO;

        if (opts.max_total_threads_per_threadgroup > 0) {
            pipe_desc.maxTotalThreadsPerThreadgroup = opts.max_total_threads_per_threadgroup;
        }
        if (opts.required_threads_per_threadgroup.width > 0 ||
            opts.required_threads_per_threadgroup.height > 0 ||
            opts.required_threads_per_threadgroup.depth > 0) {
            pipe_desc.requiredThreadsPerThreadgroup = to_mtl_size(opts.required_threads_per_threadgroup);
        }
        if (opts.optimize_for_persistent_kernel) {
            if (@available(macOS 27.0, *)) {
                pipe_desc.optimizeForPersistentKernel = YES;
            }
        }

        MTL4CompilerTaskOptions* task_opts = nil;
        {
            std::lock_guard<std::mutex> lock(impl_->archive_mu);
            auto it = impl_->loaded_archives.find(library.impl()->cache_key);
            if (it != impl_->loaded_archives.end() && it->second != nil) {
                task_opts = [MTL4CompilerTaskOptions new];
                task_opts.lookupArchives = @[it->second];
            }
        }

        NSError* err = nil;
        id<MTLComputePipelineState> pso =
            [impl_->compiler newComputePipelineStateWithDescriptor:pipe_desc
                                               compilerTaskOptions:task_opts
                                                             error:&err];
        if (!pso) {
            return make_error(ErrorCode::PipelineError,
                              "Failed to build compute pipeline '" + std::string(function_name) + "': " +
                                  format_nserror(err, "unknown"));
        }

        auto pimpl = std::make_unique<ComputePipeline::Impl>();
        pimpl->pso = pso;
        pimpl->label = std::move(label);
        return ComputePipeline(std::move(pimpl));
    }
}

Status ShaderCompiler::flush_archive_for_library(const ShaderLibrary& library) {
    if (!valid() || !library.valid()) {
        return make_error(ErrorCode::InvalidArgument, "ShaderCompiler or ShaderLibrary is invalid");
    }
    if (impl_->archive_cache_dir.empty()) {
        return make_error(ErrorCode::InvalidArgument, "Compiler archive_cache_dir was not configured");
    }
    return flush_archive_to_path(impl_->archive_cache_dir / (library.impl()->cache_key + ".mtl4archive"));
}

Status ShaderCompiler::flush_archive_to_path(const std::filesystem::path& archive_path) {
    if (!valid()) {
        return make_error(ErrorCode::InvalidArgument, "ShaderCompiler is invalid");
    }
    if (!impl_->serializer) {
        return make_error(ErrorCode::Unsupported, "Binary serialization was disabled in CompilerConfig");
    }
    std::error_code ec;
    if (archive_path.has_parent_path()) {
        std::filesystem::create_directories(archive_path.parent_path(), ec);
        if (ec) {
            return make_error(ErrorCode::IoError,
                              "Failed to create archive cache directory: " + ec.message());
        }
    }
    static std::atomic<uint64_t> tmp_seq{0};
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp_path = archive_path;
    tmp_path += ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(seq);

    @autoreleasepool {
        NSURL* tmp_url = [NSURL fileURLWithPath:to_nsstring(tmp_path.string())];
        NSError* err = nil;
        BOOL ok = [impl_->serializer serializeAsArchiveAndFlushToURL:tmp_url error:&err];
        if (!ok) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return make_error(ErrorCode::IoError,
                              format_nserror(err, "serializeAsArchiveAndFlushToURL failed"));
        }
    }

    // Atomically swap into place so any open MTL4Archive on archive_path keeps its inode intact.
    std::filesystem::rename(tmp_path, archive_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return make_error(ErrorCode::IoError,
                          "Failed to atomically publish shader archive: " + ec.message());
    }
    return {};
}

} // namespace octoling
