#include "octoling/server.hpp"

#include <boost/asio/connect.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <fmt/format.h>
#include <simdjson.h>

#include <atomic>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " : " #cond << "\n";  \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

#define CHECK_EQ(a, b)                                                                     \
    do {                                                                                   \
        const auto _va = (a);                                                              \
        const auto _vb = (b);                                                              \
        if (!(_va == _vb)) {                                                               \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " : " #a " != " #b    \
                      << "\n";                                                             \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

class CaptureWriter final : public octoling::HttpStreamWriter {
public:
    uint32_t status_code = 0;
    std::string content_type;
    std::string body;
    bool is_sse = false;
    bool sse_finished = false;
    std::vector<std::string> sse_chunks;
    size_t fail_after_chunks = std::numeric_limits<size_t>::max();

    void send_response(uint32_t code, std::string_view ct, std::string_view b) override {
        status_code = code;
        content_type = std::string(ct);
        body = std::string(b);
    }

    bool begin_sse(uint32_t code) override {
        status_code = code;
        content_type = "text/event-stream";
        is_sse = true;
        return true;
    }

    bool write_sse_chunk(std::string_view data) override {
        if (sse_chunks.size() >= fail_after_chunks) {
            return false; // Simulate client disconnect
        }
        sse_chunks.emplace_back(data);
        return true;
    }

    void finish_sse() override { sse_finished = true; }
};

class MockInferenceBackend final : public octoling::InferenceBackend {
public:
    explicit MockInferenceBackend(std::shared_ptr<const octoling::Tokenizer> tok)
        : tokenizer_(std::move(tok)) {}

    std::atomic<bool> healthy{true};
    std::mutex mu;
    octoling::GenerationRequest last_request;
    uint32_t last_chunks_emitted = 0;
    bool last_saw_cancellation = false;
    std::string next_reasoning = "Analyzing request...";
    std::string next_text = "Hello from Inkling 2 Mini!";
    std::optional<octoling::ToolCall> next_tool_call;
    std::string next_error_message;

    std::vector<octoling::ModelInfo> list_models() const override {
        return {octoling::ModelInfo{
            .id = "inkling-2-mini",
            .owned_by = "thinkingmachines",
            .created = 1763596800,
            .max_context_length = octoling::ModelConfig::max_seq_len,
            .supports_vision = true,
            .supports_tools = true,
            .supports_varloop = true,
        }};
    }

    octoling::HealthStatus get_health() const override {
        return octoling::HealthStatus{
            .healthy = healthy.load(),
            .status = healthy.load() ? "ok" : "degraded",
            .model_id = "inkling-2-mini",
            .precision_profile = octoling::PrecisionProfile::TurboSafe,
            .thermal_state = octoling::ThermalState::Nominal,
            .active_streams = 2,
            .uptime_seconds = 1234,
        };
    }

    octoling::MetricsSnapshot get_metrics() const override {
        return octoling::MetricsSnapshot{
            .decode_tok_per_sec = 128.5,
            .prefill_tok_per_sec = 4850.0,
            .avg_ttft_ms = 52.3,
            .p99_ttft_ms = 89.1,
            .active_streams = 2,
            .total_requests = 42,
            .total_prompt_tokens = 120000,
            .total_completion_tokens = 8500,
            .thermal_state = octoling::ThermalState::Nominal,
            .radix_cache_hit_tokens = 96000,
            .radix_cache_miss_tokens = 24000,
            .radix_cache_used_bytes = 2147483648ULL,
            .radix_cache_capacity_bytes = 51539607552ULL,
            .dspark_acceptance_rate = 0.84,
            .grammar_bypass_count = 3,
        };
    }

    void generate(
        const octoling::GenerationRequest& req,
        const std::function<bool(const octoling::StreamChunk&)>& on_chunk) override
    {
        std::string reasoning;
        std::string text;
        std::optional<octoling::ToolCall> tc;
        std::string err_msg;
        {
            std::lock_guard<std::mutex> lk(mu);
            last_request = req;
            last_chunks_emitted = 0;
            last_saw_cancellation = false;
            reasoning = next_reasoning;
            text = next_text;
            tc = next_tool_call;
            err_msg = next_error_message;
        }

        if (!err_msg.empty()) {
            octoling::StreamChunk ech;
            ech.is_final = true;
            ech.finish_reason = "error";
            ech.error_message = err_msg;
            (void)on_chunk(ech);
            return;
        }

        // If a compiled grammar is wired in, verify every token of our mock JSON output passes it!
        if (req.compiled_grammar) {
            octoling::GrammarMatcher gm(req.compiled_grammar);
            auto toks = tokenizer_->encode(text, false);
            for (octoling::TokenId tid : toks) {
                auto mask = gm.compute_mask();
                CHECK(mask.is_allowed(tid));
                CHECK(gm.accept_token(tid));
            }
            CHECK(gm.is_accepting());
        }

        uint32_t emitted = 0;
        if (!reasoning.empty()) {
            octoling::StreamChunk ch;
            ch.reasoning_text = reasoning;
            ch.completion_tokens = ++emitted;
            if (!on_chunk(ch) || req.is_cancelled()) {
                std::lock_guard<std::mutex> lk(mu);
                last_chunks_emitted = emitted;
                last_saw_cancellation = true;
                return;
            }
        }

        // Stream text in 4-byte slices to test multi-chunk SSE & cancellation
        for (size_t pos = 0; pos < text.size(); pos += 4) {
            octoling::StreamChunk ch;
            ch.text = text.substr(pos, std::min<size_t>(4, text.size() - pos));
            ch.completion_tokens = ++emitted;
            if (!on_chunk(ch) || req.is_cancelled()) {
                std::lock_guard<std::mutex> lk(mu);
                last_chunks_emitted = emitted;
                last_saw_cancellation = true;
                return;
            }
        }

        if (tc.has_value()) {
            octoling::StreamChunk ch;
            ch.tool_call = tc;
            ch.completion_tokens = ++emitted;
            if (!on_chunk(ch) || req.is_cancelled()) {
                std::lock_guard<std::mutex> lk(mu);
                last_chunks_emitted = emitted;
                last_saw_cancellation = true;
                return;
            }
        }

        octoling::StreamChunk fin;
        fin.is_final = true;
        fin.finish_reason = tc.has_value() ? "tool_calls" : "stop";
        fin.prompt_tokens = static_cast<uint32_t>(req.prompt_tokens.size());
        fin.completion_tokens = emitted;
        (void)on_chunk(fin);

        std::lock_guard<std::mutex> lk(mu);
        last_chunks_emitted = emitted;
    }

private:
    std::shared_ptr<const octoling::Tokenizer> tokenizer_;
};

simdjson::dom::element parse_json_or_fail(simdjson::dom::parser& p, std::string_view text) {
    simdjson::dom::element el;
    auto err = p.parse(text.data(), text.size()).get(el);
    if (err) {
        std::cerr << "[FAIL] Invalid JSON response: " << simdjson::error_message(err)
                  << "\n  payload: " << text << "\n";
        ++g_failures;
    }
    return el;
}

} // namespace

int main() {
    using namespace octoling;

    auto tok_res = Tokenizer::load(OCTOLING_MODEL_DIR);
    if (!tok_res) {
        std::cerr << "[FATAL] Tokenizer::load failed: " << tok_res.error().message << "\n";
        return 1;
    }
    auto tokenizer = std::make_shared<Tokenizer>(std::move(*tok_res));
    auto grammar_idx_res = VocabGrammarIndex::build(*tokenizer);
    if (!grammar_idx_res) {
        std::cerr << "[FATAL] VocabGrammarIndex::build failed: " << grammar_idx_res.error().message << "\n";
        return 1;
    }
    auto backend = std::make_shared<MockInferenceBackend>(tokenizer);
    auto router = std::make_shared<HttpRouter>(backend, tokenizer, *grammar_idx_res);

    // -------------------------------------------------------------------------
    // 1. GET /health & GET /metrics (JSON + Prometheus) & GET /v1/models
    // -------------------------------------------------------------------------
    {
        CaptureWriter w;
        router->handle(HttpRequest{.method = "GET", .target = "/health"}, w);
        CHECK_EQ(w.status_code, 200u);
        simdjson::dom::parser p;
        auto doc = parse_json_or_fail(p, w.body);
        CHECK_EQ(doc["status"].get_string().value(), "ok");
        CHECK_EQ(doc["precision_profile"].get_string().value(), "turbo-safe");
        CHECK_EQ(doc["thermal_state"].get_string().value(), "nominal");

        backend->healthy.store(false);
        CaptureWriter w_bad;
        router->handle(HttpRequest{.method = "GET", .target = "/health"}, w_bad);
        CHECK_EQ(w_bad.status_code, 503u);
        backend->healthy.store(true);
    }

    {
        CaptureWriter w;
        router->handle(HttpRequest{.method = "GET", .target = "/metrics"}, w);
        CHECK_EQ(w.status_code, 200u);
        simdjson::dom::parser p;
        auto doc = parse_json_or_fail(p, w.body);
        CHECK(doc["decode_tok_per_sec"].get_double().value() > 100.0);
        CHECK_EQ(doc["radix_cache"]["hit_tokens"].get_uint64().value(), 96000u);
        CHECK_EQ(doc["grammar_bypass_count"].get_uint64().value(), 3u);

        CaptureWriter wp;
        router->handle(HttpRequest{.method = "GET", .target = "/metrics?format=prometheus"}, wp);
        CHECK_EQ(wp.status_code, 200u);
        CHECK(wp.body.find("octoling_decode_tokens_per_second 128.500") != std::string::npos);
        CHECK(wp.body.find("octoling_radix_cache_hit_ratio 0.800000") != std::string::npos);
    }

    {
        CaptureWriter w;
        router->handle(HttpRequest{.method = "GET", .target = "/v1/models"}, w);
        CHECK_EQ(w.status_code, 200u);
        simdjson::dom::parser p;
        auto doc = parse_json_or_fail(p, w.body);
        CHECK_EQ(doc["object"].get_string().value(), "list");
        CHECK_EQ(doc["data"].at(0)["id"].get_string().value(), "inkling-2-mini");
    }

    // -------------------------------------------------------------------------
    // 2. OpenAI POST /v1/chat/completions (non-streaming + multimodal + varloop + json_schema)
    // -------------------------------------------------------------------------
    {
        backend->next_reasoning = "";
        backend->next_text = R"({"answer":"yes","confidence":0.95})";
        backend->next_tool_call = std::nullopt;

        const std::string body = R"({
            "model": "inkling-2-mini",
            "reasoning_effort": "low",
            "varloop": 5,
            "temperature": 0.2,
            "max_tokens": 256,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "verdict",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "answer": {"enum": ["yes", "no"]},
                            "confidence": {"type": "number"}
                        },
                        "required": ["answer", "confidence"],
                        "additionalProperties": false
                    }
                }
            },
            "messages": [
                {"role": "system", "content": "Respond in JSON."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Inspect both images."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}}
                ]}
            ]
        })";

        CaptureWriter w;
        router->handle(HttpRequest{.method = "POST", .target = "/v1/chat/completions", .body = body}, w);
        CHECK_EQ(w.status_code, 200u);
        simdjson::dom::parser p;
        auto doc = parse_json_or_fail(p, w.body);
        CHECK_EQ(doc["object"].get_string().value(), "chat.completion");
        CHECK_EQ(doc["choices"].at(0)["message"]["content"].get_string().value(),
                 R"({"answer":"yes","confidence":0.95})");
        CHECK_EQ(doc["choices"].at(0)["finish_reason"].get_string().value(), "stop");

        // Verify backend received exact options, multimodal payloads, and compiled grammar!
        CHECK_EQ(backend->last_request.varloop_passes, 5u);
        CHECK(backend->last_request.reasoning_effort.has_value());
        CHECK_EQ(*backend->last_request.reasoning_effort, "low");
        CHECK(backend->last_request.compiled_grammar != nullptr);
        CHECK_EQ(backend->last_request.images.size(), 2u);
        if (backend->last_request.images.size() == 2) {
            CHECK_EQ(backend->last_request.images[0].source_type, ImagePayload::SourceType::Base64);
            CHECK_EQ(backend->last_request.images[0].media_type, "image/png");
            CHECK_EQ(backend->last_request.images[0].data, "iVBORw0KGgo=");
            CHECK_EQ(backend->last_request.images[1].source_type, ImagePayload::SourceType::Url);
            CHECK_EQ(backend->last_request.images[1].data, "https://example.com/photo.jpg");
        }
    }

    // -------------------------------------------------------------------------
    // 3. OpenAI POST /v1/chat/completions (streaming SSE + include_usage + reasoning)
    // -------------------------------------------------------------------------
    {
        backend->next_reasoning = "Thinking step.";
        backend->next_text = "Streaming works!";
        backend->next_tool_call = std::nullopt;

        const std::string body = R"({
            "model": "inkling-2-mini",
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "Stream hello"}]
        })";

        CaptureWriter w;
        router->handle(HttpRequest{.method = "POST", .target = "/v1/chat/completions", .body = body}, w);
        CHECK_EQ(w.status_code, 200u);
        CHECK(w.is_sse);
        CHECK(w.sse_finished);
        CHECK(w.sse_chunks.size() >= 5);
        CHECK_EQ(w.sse_chunks.back(), "data: [DONE]\n\n");

        std::string reassembled_text;
        std::string reassembled_reasoning;
        bool saw_usage = false;
        simdjson::dom::parser p;
        for (size_t i = 0; i + 1 < w.sse_chunks.size(); ++i) {
            const std::string& ev = w.sse_chunks[i];
            CHECK(ev.starts_with("data: "));
            std::string_view payload(ev.data() + 6, ev.size() - 8);
            auto doc = parse_json_or_fail(p, payload);
            CHECK_EQ(doc["object"].get_string().value(), "chat.completion.chunk");
            if (simdjson::dom::object u; doc["usage"].get_object().get(u) == simdjson::SUCCESS) {
                saw_usage = true;
            }
            if (simdjson::dom::array ch; doc["choices"].get_array().get(ch) == simdjson::SUCCESS &&
                ch.size() > 0) {
                auto delta = ch.at(0)["delta"];
                if (std::string_view s; delta["content"].get_string().get(s) == simdjson::SUCCESS) {
                    reassembled_text.append(s);
                }
                if (std::string_view r; delta["reasoning_content"].get_string().get(r) == simdjson::SUCCESS) {
                    reassembled_reasoning.append(r);
                }
            }
        }
        CHECK_EQ(reassembled_text, "Streaming works!");
        CHECK_EQ(reassembled_reasoning, "Thinking step.");
        CHECK(saw_usage);
    }

    // -------------------------------------------------------------------------
    // 4. OpenAI POST /v1/completions (streaming + non-streaming)
    // -------------------------------------------------------------------------
    {
        backend->next_reasoning = "";
        backend->next_text = " world";
        const std::string body = R"({"model":"inkling-2-mini","prompt":"Hello","stream":false})";
        CaptureWriter w;
        router->handle(HttpRequest{.method = "POST", .target = "/v1/completions", .body = body}, w);
        CHECK_EQ(w.status_code, 200u);
        simdjson::dom::parser p;
        auto doc = parse_json_or_fail(p, w.body);
        CHECK_EQ(doc["object"].get_string().value(), "text_completion");
        CHECK_EQ(doc["choices"].at(0)["text"].get_string().value(), " world");
    }

    // -------------------------------------------------------------------------
    // 5. Anthropic POST /v1/messages (streaming SSE event lifecycle + thinking + text + tool_use)
    // -------------------------------------------------------------------------
    {
        backend->next_reasoning = "Let me check.";
        backend->next_text = "Calling tool now.";
        backend->next_tool_call = ToolCall{
            .id = "toolu_42",
            .name = "read_file",
            .arguments_json = R"({"path":"CMakeLists.txt"})",
        };

        const std::string body = R"({
            "model": "inkling-2-mini",
            "max_tokens": 512,
            "stream": true,
            "thinking": {"type": "enabled", "budget_tokens": 8192},
            "system": "You are a coding assistant.",
            "tools": [{
                "name": "read_file",
                "description": "Read a workspace file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Inspect CMakeLists.txt"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQ"}}
                ]}
            ]
        })";

        CaptureWriter w;
        router->handle(HttpRequest{.method = "POST", .target = "/v1/messages", .body = body}, w);
        CHECK_EQ(w.status_code, 200u);
        CHECK(w.is_sse);
        CHECK(w.sse_finished);

        std::vector<std::string> event_names;
        std::string thinking_acc;
        std::string text_acc;
        std::string tool_json_acc;
        std::string final_stop_reason;

        simdjson::dom::parser p;
        for (const std::string& raw_ev : w.sse_chunks) {
            const size_t nl = raw_ev.find('\n');
            CHECK(nl != std::string::npos);
            CHECK(raw_ev.starts_with("event: "));
            std::string ev_name = raw_ev.substr(7, nl - 7);
            event_names.push_back(ev_name);

            const size_t dpos = raw_ev.find("data: ", nl);
            CHECK(dpos != std::string::npos);
            std::string_view json_sv(raw_ev.data() + dpos + 6, raw_ev.size() - dpos - 8);
            auto doc = parse_json_or_fail(p, json_sv);
            CHECK_EQ(doc["type"].get_string().value(), ev_name);

            if (ev_name == "content_block_delta") {
                auto delta = doc["delta"];
                std::string_view dtype = delta["type"].get_string().value();
                if (dtype == "thinking_delta") {
                    thinking_acc.append(delta["thinking"].get_string().value());
                } else if (dtype == "text_delta") {
                    text_acc.append(delta["text"].get_string().value());
                } else if (dtype == "input_json_delta") {
                    tool_json_acc.append(delta["partial_json"].get_string().value());
                }
            } else if (ev_name == "message_delta") {
                final_stop_reason = std::string(doc["delta"]["stop_reason"].get_string().value());
            }
        }

        CHECK(!event_names.empty());
        CHECK_EQ(event_names.front(), "message_start");
        CHECK_EQ(event_names.back(), "message_stop");
        CHECK_EQ(thinking_acc, "Let me check.");
        CHECK_EQ(text_acc, "Calling tool now.");
        CHECK_EQ(tool_json_acc, R"({"path":"CMakeLists.txt"})");
        CHECK_EQ(final_stop_reason, "tool_use");
        CHECK_EQ(backend->last_request.images.size(), 1u);
        CHECK_EQ(backend->last_request.images[0].media_type, "image/jpeg");
    }

    // -------------------------------------------------------------------------
    // 6. Anthropic Non-Streaming + JSON Schema via output_config.format
    // -------------------------------------------------------------------------
    {
        backend->next_reasoning = "";
        backend->next_text = R"({"ok":true})";
        backend->next_tool_call = std::nullopt;

        const std::string body = R"({
            "model": "inkling-2-mini",
            "max_tokens": 128,
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}
                }
            },
            "messages": [{"role":"user","content":"Return ok"}]
        })";
        CaptureWriter w;
        router->handle(HttpRequest{.method = "POST", .target = "/v1/messages", .body = body}, w);
        CHECK_EQ(w.status_code, 200u);
        simdjson::dom::parser p;
        auto doc = parse_json_or_fail(p, w.body);
        CHECK_EQ(doc["type"].get_string().value(), "message");
        CHECK_EQ(doc["content"].at(0)["text"].get_string().value(), R"({"ok":true})");
        CHECK_EQ(doc["stop_reason"].get_string().value(), "end_turn");
        CHECK(backend->last_request.compiled_grammar != nullptr);
    }

    // -------------------------------------------------------------------------
    // 7. Client-Disconnect Cancellation Propagation
    // -------------------------------------------------------------------------
    {
        backend->next_reasoning = "";
        backend->next_text = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        backend->next_tool_call = std::nullopt;

        CaptureWriter w;
        w.fail_after_chunks = 2; // Disconnect after role chunk + 1 delta chunk
        const std::string body =
            R"({"model":"inkling-2-mini","stream":true,"messages":[{"role":"user","content":"Long stream"}]})";
        router->handle(HttpRequest{.method = "POST", .target = "/v1/chat/completions", .body = body}, w);
        CHECK(backend->last_saw_cancellation);
        CHECK(backend->last_chunks_emitted <= 3);
    }

    // -------------------------------------------------------------------------
    // 8. Validation & Error Status Compliance (varloop bounds, CORS, 404, 405, missing max_tokens)
    // -------------------------------------------------------------------------
    {
        CaptureWriter w1, w2, w3, w4, w5, w6;
        router->handle(HttpRequest{.method = "POST", .target = "/v1/chat/completions",
                                   .body = R"({"varloop":11,"messages":[{"role":"user","content":"hi"}]})"},
                       w1);
        CHECK_EQ(w1.status_code, 400u);

        router->handle(HttpRequest{.method = "POST", .target = "/v1/chat/completions",
                                   .body = R"({"varloop":0,"messages":[{"role":"user","content":"hi"}]})"},
                       w2);
        CHECK_EQ(w2.status_code, 400u);

        router->handle(HttpRequest{.method = "POST", .target = "/v1/messages",
                                   .body = R"({"messages":[{"role":"user","content":"missing max_tokens"}]})"},
                       w3);
        CHECK_EQ(w3.status_code, 400u);

        router->handle(HttpRequest{.method = "OPTIONS", .target = "/v1/chat/completions"}, w4);
        CHECK_EQ(w4.status_code, 204u);

        router->handle(HttpRequest{.method = "GET", .target = "/v1/unknown"}, w5);
        CHECK_EQ(w5.status_code, 404u);

        router->handle(HttpRequest{.method = "DELETE", .target = "/health"}, w6);
        CHECK_EQ(w6.status_code, 405u);
    }

    // -------------------------------------------------------------------------
    // 8b. Verifier-1 Regression Tests (Errors, Anthropic Block Order, Input Validation, Completions)
    // -------------------------------------------------------------------------
    {
        // Default worker pool supports 16+ concurrent SSE streams
        ServerConfig def_cfg;
        CHECK(def_cfg.worker_threads >= 16u);

        // Backend error propagation: OpenAI non-streaming -> 500, Anthropic non-streaming -> 500,
        // Anthropic SSE -> event: error (NOT end_turn!)
        backend->next_error_message = "GPU OOM during prefill";
        {
            CaptureWriter wo;
            router->handle(HttpRequest{.method = "POST", .target = "/v1/chat/completions",
                                       .body = R"({"model":"inkling-2-mini","messages":[{"role":"user","content":"hi"}]})"},
                           wo);
            CHECK_EQ(wo.status_code, 500u);
            simdjson::dom::parser p;
            auto doc = parse_json_or_fail(p, wo.body);
            CHECK_EQ(doc["error"]["message"].get_string().value(), "GPU OOM during prefill");
        }
        {
            CaptureWriter wa;
            router->handle(HttpRequest{.method = "POST", .target = "/v1/messages",
                                       .body = R"({"model":"inkling-2-mini","max_tokens":64,"messages":[{"role":"user","content":"hi"}]})"},
                           wa);
            CHECK_EQ(wa.status_code, 500u);
            simdjson::dom::parser p;
            auto doc = parse_json_or_fail(p, wa.body);
            CHECK_EQ(doc["type"].get_string().value(), "error");
            CHECK_EQ(doc["error"]["message"].get_string().value(), "GPU OOM during prefill");
        }
        {
            CaptureWriter was;
            router->handle(HttpRequest{.method = "POST", .target = "/v1/messages",
                                       .body = R"({"model":"inkling-2-mini","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]})"},
                           was);
            CHECK_EQ(was.status_code, 200u);
            CHECK(was.is_sse);
            bool saw_error_event = false;
            bool saw_end_turn = false;
            for (const auto& ev : was.sse_chunks) {
                if (ev.starts_with("event: error\n")) saw_error_event = true;
                if (ev.find("end_turn") != std::string::npos) saw_end_turn = true;
            }
            CHECK(saw_error_event);
            CHECK(!saw_end_turn);
        }
        backend->next_error_message.clear();

        // Anthropic [{"type":"tool_result"}, {"type":"text"}] preserves tool BEFORE user order!
        backend->next_reasoning = "";
        backend->next_text = "Thanks";
        backend->next_tool_call = std::nullopt;
        {
            const std::string order_body = R"({
                "model": "inkling-2-mini",
                "max_tokens": 128,
                "messages": [
                    {"role": "assistant", "content": [{"type":"tool_use","id":"tu_1","name":"calc","input":{"x":1}}]},
                    {"role": "user", "content": [
                        {"type":"tool_result","tool_use_id":"tu_1","content":"42"},
                        {"type":"text","text":"Now summarize."}
                    ]}
                ]
            })";
            CaptureWriter w;
            router->handle(HttpRequest{.method = "POST", .target = "/v1/messages", .body = order_body}, w);
            CHECK_EQ(w.status_code, 200u);
            const std::string& rp = backend->last_request.rendered_prompt;
            const size_t tool_pos = rp.find("<|message_tool|>calc<|content_text|>42<|end_message|>");
            const size_t user_pos = rp.find("<|message_user|><|content_text|>Now summarize.<|end_message|>");
            CHECK(tool_pos != std::string::npos);
            CHECK(user_pos != std::string::npos);
            CHECK(tool_pos < user_pos);
        }

        // Anthropic non-streaming malformed/truncated tool_use arguments fall back to "{}" (valid JSON!)
        backend->next_reasoning = "";
        backend->next_text = "";
        backend->next_tool_call = ToolCall{.id = "tu_bad", .name = "fn", .arguments_json = "{\"truncated"};
        {
            CaptureWriter w;
            router->handle(HttpRequest{.method = "POST", .target = "/v1/messages",
                                       .body = R"({"model":"inkling-2-mini","max_tokens":64,"messages":[{"role":"user","content":"go"}]})"},
                           w);
            CHECK_EQ(w.status_code, 200u);
            simdjson::dom::parser p;
            auto doc = parse_json_or_fail(p, w.body);
            CHECK_EQ(doc["content"].at(0)["type"].get_string().value(), "tool_use");
        }
        backend->next_tool_call = std::nullopt;

        // /v1/completions prompt array validation & streaming usage
        backend->next_text = " ok";
        {
            CaptureWriter w_bad_tok, w_empty, w_str_arr, w_sse;
            router->handle(HttpRequest{.method = "POST", .target = "/v1/completions",
                                       .body = R"({"model":"inkling-2-mini","prompt":[10,200058]})"},
                           w_bad_tok);
            CHECK_EQ(w_bad_tok.status_code, 400u);

            router->handle(HttpRequest{.method = "POST", .target = "/v1/completions",
                                       .body = R"({"model":"inkling-2-mini","prompt":[]})"},
                           w_empty);
            CHECK_EQ(w_empty.status_code, 400u);

            router->handle(HttpRequest{.method = "POST", .target = "/v1/completions",
                                       .body = R"({"model":"inkling-2-mini","prompt":["Hello"]})"},
                           w_str_arr);
            CHECK_EQ(w_str_arr.status_code, 200u);
            CHECK(!backend->last_request.prompt_tokens.empty());

            router->handle(HttpRequest{.method = "POST", .target = "/v1/completions",
                                       .body = R"({"model":"inkling-2-mini","prompt":"Hello","stream":true,"stream_options":{"include_usage":true}})"},
                           w_sse);
            CHECK_EQ(w_sse.status_code, 200u);
            CHECK(w_sse.is_sse);
            CHECK_EQ(w_sse.sse_chunks.back(), "data: [DONE]\n\n");
            bool saw_usage = false;
            for (const auto& c : w_sse.sse_chunks) {
                if (c.find("\"usage\":") != std::string::npos) saw_usage = true;
            }
            CHECK(saw_usage);
        }
    }

    // -------------------------------------------------------------------------
    // 9. Optional Live Loopback TCP Test (Boost.Beast Client <-> HttpServer on 127.0.0.1:0)
    // -------------------------------------------------------------------------
    {
        backend->next_reasoning = "";
        backend->next_text = "Live TCP SSE OK!";
        backend->next_tool_call = std::nullopt;

        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0; // Ephemeral port
        cfg.io_threads = 1;
        cfg.worker_threads = 2;

        HttpServer server(cfg, router);
        auto st = server.start();
        if (!st) {
            std::cout << "[test_server] Skipping live loopback socket test (sandbox bind restricted: "
                      << st.error().message << ")\n";
        } else {
            namespace asio = boost::asio;
            namespace beast = boost::beast;
            namespace http = beast::http;
            using tcp = asio::ip::tcp;

            const uint16_t port = server.bound_port();
            CHECK(port != 0);

            asio::io_context ioc;
            auto do_http = [&](http::verb verb, std::string_view target, std::string_view body) {
                tcp::socket sock(ioc);
                sock.connect(tcp::endpoint(asio::ip::make_address("127.0.0.1"), port));
                http::request<http::string_body> req{verb, target, 11};
                req.set(http::field::host, "127.0.0.1");
                if (!body.empty()) {
                    req.set(http::field::content_type, "application/json");
                    req.body() = std::string(body);
                    req.prepare_payload();
                }
                http::write(sock, req);
                beast::flat_buffer buf;
                http::response<http::string_body> resp;
                http::read(sock, buf, resp);
                beast::error_code ec;
                sock.shutdown(tcp::socket::shutdown_both, ec);
                return resp;
            };

            try {
                auto health_resp = do_http(http::verb::get, "/health", "");
                CHECK_EQ(health_resp.result_int(), 200u);
                CHECK(health_resp.body().find("\"healthy\":true") != std::string::npos);

                auto sse_resp = do_http(
                    http::verb::post, "/v1/chat/completions",
                    R"({"model":"inkling-2-mini","stream":true,"messages":[{"role":"user","content":"ping"}]})");
                CHECK_EQ(sse_resp.result_int(), 200u);
                CHECK(sse_resp.body().find("data: [DONE]\n\n") != std::string::npos);
                CHECK(sse_resp.body().find("Live") != std::string::npos);

                std::cout << fmt::format(
                    "[test_server] Live Boost.Beast TCP + chunked SSE loopback test passed on 127.0.0.1:{}\n",
                    port);
            } catch (const boost::system::system_error& e) {
                std::cout << "[test_server] Skipping live loopback connect test (sandbox socket restricted: "
                          << e.what() << ")\n";
            }

            server.stop();
        }
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_server: all assertions passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_server: " << g_failures << " failure(s).\n";
    return 1;
}
