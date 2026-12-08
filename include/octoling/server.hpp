#pragma once

#include "octoling/grammar.hpp"
#include "octoling/tokenizer.hpp"
#include "octoling/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace octoling {

// -----------------------------------------------------------------------------
// Multimodal Image Payload Handoff (to 16-Core ANE ViT / IOSurface pipeline)
// -----------------------------------------------------------------------------
struct ImagePayload {
    enum class SourceType : uint8_t {
        Base64 = 0,
        Url = 1,
    };

    SourceType source_type = SourceType::Base64;
    std::string media_type; // e.g. "image/png", "image/jpeg", "image/webp"
    std::string data;       // Raw base64 payload (without data:...;base64, prefix) or URL
};

// -----------------------------------------------------------------------------
// Structured Output / Response Format Specification
// -----------------------------------------------------------------------------
enum class ResponseFormatType : uint8_t {
    Text = 0,
    JsonObject = 1,
    JsonSchema = 2,
};

struct ResponseFormatSpec {
    ResponseFormatType type = ResponseFormatType::Text;
    std::string schema_name;
    std::string schema_json;
    bool strict = true;
};

// -----------------------------------------------------------------------------
// Backend Generation Request & Streaming Chunk Contract
// -----------------------------------------------------------------------------
struct GenerationRequest {
    std::string request_id;
    std::string model = "inkling-2-mini";

    // Rendered & tokenized prompt ready for prefill / radix cache lookup
    std::vector<TokenId> prompt_tokens;
    std::string rendered_prompt;

    // Multimodal images in appearance order (matching <|unused_200054|> placeholders)
    std::vector<ImagePayload> images;

    // Sampling controls
    uint32_t max_tokens = 4096;
    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    std::optional<uint64_t> seed;
    std::vector<std::string> stop_sequences;
    std::vector<TokenId> stop_token_ids = {ModelConfig::eos_token_id};

    // Inkling 2 Mini reasoning & varloop controls
    // Note: DSpark runs ONLY when varloop_passes == 3 (Pillar 3 / Pillar 5 invariant).
    std::optional<std::string> reasoning_effort;
    uint32_t varloop_passes = ModelConfig::default_loop_passes; // N in [1..10]

    // Optional xgrammar-compatible structured constraint (compiled & ready for Super Core #1)
    ResponseFormatSpec response_format;
    std::shared_ptr<const CompiledGrammar> compiled_grammar;

    bool stream = false;
    bool include_usage = false;

    // Cooperative cancellation token (flipped to true on client disconnect or timeout)
    std::shared_ptr<std::atomic<bool>> cancel_flag;

    [[nodiscard]] bool is_cancelled() const noexcept {
        return cancel_flag && cancel_flag->load(std::memory_order_relaxed);
    }
};

struct StreamChunk {
    TokenId token_id = -1;
    std::string text;                      // UTF-8 delta for main assistant content
    std::string reasoning_text;            // UTF-8 delta for reasoning/thinking channel
    std::optional<ToolCall> tool_call;     // Completed or delta structured tool call
    bool is_final = false;
    std::string finish_reason;             // "stop", "length", "tool_calls", "cancelled", "error"
    std::string error_message;

    // Usage & latency telemetry populated on final chunk (or running updates)
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    double ttft_ms = 0.0;
    double decode_tok_per_sec = 0.0;
};

// -----------------------------------------------------------------------------
// Backend Model, Health & Metrics Contracts
// -----------------------------------------------------------------------------
struct ModelInfo {
    std::string id = "inkling-2-mini";
    std::string owned_by = "thinkingmachines";
    int64_t created = 1763596800; // 2025-11-20 release baseline
    uint32_t max_context_length = ModelConfig::max_seq_len;
    bool supports_vision = true;
    bool supports_tools = true;
    bool supports_varloop = true;
};

struct HealthStatus {
    bool healthy = true;
    std::string status = "ok"; // "ok", "loading", "degraded"
    std::string model_id = "inkling-2-mini";
    PrecisionProfile precision_profile = PrecisionProfile::TurboSafe;
    ThermalState thermal_state = ThermalState::Nominal;
    uint32_t active_streams = 0;
    uint64_t uptime_seconds = 0;
};

struct MetricsSnapshot {
    double decode_tok_per_sec = 0.0;
    double prefill_tok_per_sec = 0.0;
    double avg_ttft_ms = 0.0;
    double p99_ttft_ms = 0.0;
    uint32_t active_streams = 0;
    uint64_t total_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_completion_tokens = 0;
    ThermalState thermal_state = ThermalState::Nominal;

    // Hot Unified-RAM Radix Prefix Pool stats (Pillar 4)
    uint64_t radix_cache_hit_tokens = 0;
    uint64_t radix_cache_miss_tokens = 0;
    uint64_t radix_cache_used_bytes = 0;
    uint64_t radix_cache_capacity_bytes = 0;

    // DSpark & Empty-Intersection Guard telemetry (Pillar 3)
    double dspark_acceptance_rate = 0.0;
    uint64_t grammar_bypass_count = 0;
};

// -----------------------------------------------------------------------------
// Abstract C++23 InferenceBackend Interface (implemented by engine or mocks)
// -----------------------------------------------------------------------------
class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;

    [[nodiscard]] virtual std::vector<ModelInfo> list_models() const = 0;
    [[nodiscard]] virtual HealthStatus get_health() const = 0;
    [[nodiscard]] virtual MetricsSnapshot get_metrics() const = 0;

    // Synchronous/blocking-on-caller-thread streaming generation callback.
    // The backend invokes on_chunk(chunk) for each generated delta and once more
    // with chunk.is_final == true. Returning false from on_chunk requests immediate
    // cancellation (in addition to req.is_cancelled()).
    virtual void generate(
        const GenerationRequest& req,
        const std::function<bool(const StreamChunk&)>& on_chunk) = 0;
};

// -----------------------------------------------------------------------------
// Transport-Agnostic HTTP Request / Streaming Writer (enables zero-socket unit tests)
// -----------------------------------------------------------------------------
struct HttpRequest {
    std::string method; // "GET", "POST", "OPTIONS"
    std::string target; // e.g. "/v1/chat/completions", "/v1/messages", "/metrics?format=prometheus"
    std::unordered_map<std::string, std::string> headers; // lowercased header keys
    std::string body;

    [[nodiscard]] std::string_view header(std::string_view lower_key) const noexcept {
        auto it = headers.find(std::string(lower_key));
        if (it == headers.end()) return {};
        return it->second;
    }
};

class HttpStreamWriter {
public:
    virtual ~HttpStreamWriter() = default;

    // Send a complete non-streaming HTTP response.
    virtual void send_response(
        uint32_t status_code,
        std::string_view content_type,
        std::string_view body) = 0;

    // Begin a chunked SSE streaming response (HTTP 200 text/event-stream).
    // Returns false if client has disconnected.
    virtual bool begin_sse(uint32_t status_code = 200) = 0;

    // Flush one raw SSE chunk to the client. Returns false on disconnect/write error.
    virtual bool write_sse_chunk(std::string_view data) = 0;

    // Finalize the SSE stream cleanly.
    virtual void finish_sse() = 0;

    // Optional hook allowing server transport to trigger cooperative cancellation on shutdown.
    virtual void bind_cancel_flag(std::shared_ptr<std::atomic<bool>> /*flag*/) {}
};

// -----------------------------------------------------------------------------
// OpenAI & Anthropic Protocol Router
// Endpoints:
//   OpenAI:    POST /v1/chat/completions, POST /v1/completions, GET /v1/models
//   Anthropic: POST /v1/messages
//   Telemetry: GET /health, GET /metrics
// -----------------------------------------------------------------------------
class HttpRouter {
public:
    HttpRouter(
        std::shared_ptr<InferenceBackend> backend,
        std::shared_ptr<const Tokenizer> tokenizer,
        std::shared_ptr<const VocabGrammarIndex> grammar_index = nullptr);
    ~HttpRouter();

    void handle(const HttpRequest& req, HttpStreamWriter& writer) const;

    // Helper for stringifying ThermalState / PrecisionProfile
    [[nodiscard]] static std::string_view thermal_state_name(ThermalState state) noexcept;
    [[nodiscard]] static std::string_view precision_profile_name(PrecisionProfile profile) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Low-Overhead Boost.Beast / Boost.Asio Local HTTP/SSE Server
// Zero spin loops (kqueue-driven); parked CV worker threads support B = 1..16+
// concurrent SSE agents while keeping idle host CPU ~0%.
// -----------------------------------------------------------------------------
struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080; // Use 0 for ephemeral loopback port
    uint32_t io_threads = 1;
    uint32_t worker_threads = 32; // Supports 16+ concurrent SSE agents + health/metrics probes
    size_t max_body_bytes = 64 * 1024 * 1024; // 64 MiB (multimodal base64 images)
};

class HttpServer {
public:
    HttpServer(ServerConfig config, std::shared_ptr<HttpRouter> router);
    ~HttpServer();
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Bind socket and start non-blocking kqueue event loop + bounded worker pool.
    [[nodiscard]] Status start();

    // Gracefully stop accepting connections and join all threads.
    void stop();

    [[nodiscard]] uint16_t bound_port() const noexcept;
    [[nodiscard]] bool is_running() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace octoling
