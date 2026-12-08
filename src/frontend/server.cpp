#include "octoling/server.hpp"

#include <boost/asio/bind_executor.hpp>
#include <boost/asio/dispatch.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/strand.hpp>
#include <boost/asio/thread_pool.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <fmt/format.h>
#include <simdjson.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_set>
#include <utility>

namespace octoling {

namespace {

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
using tcp = asio::ip::tcp;

std::atomic<uint64_t> g_req_counter{1};

[[nodiscard]] int64_t unix_timestamp_sec() noexcept {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

[[nodiscard]] std::string make_id(std::string_view prefix) {
    const uint64_t seq = g_req_counter.fetch_add(1, std::memory_order_relaxed);
    const uint64_t ts = static_cast<uint64_t>(unix_timestamp_sec());
    return fmt::format("{}_{:x}_{:06x}", prefix, ts, seq);
}

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    }
    return out;
}

void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    out.append(fmt::format("\\u{:04x}", static_cast<unsigned int>(c)));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

[[nodiscard]] std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    append_json_escaped(out, s);
    return out;
}

void serialize_dom_element(std::string& out, simdjson::dom::element elem) {
    switch (elem.type()) {
        case simdjson::dom::element_type::OBJECT: {
            out.push_back('{');
            bool first = true;
            for (auto f : elem.get_object().value()) {
                if (!first) out.push_back(',');
                first = false;
                append_json_escaped(out, f.key);
                out.push_back(':');
                serialize_dom_element(out, f.value);
            }
            out.push_back('}');
            break;
        }
        case simdjson::dom::element_type::ARRAY: {
            out.push_back('[');
            bool first = true;
            for (auto item : elem.get_array().value()) {
                if (!first) out.push_back(',');
                first = false;
                serialize_dom_element(out, item);
            }
            out.push_back(']');
            break;
        }
        case simdjson::dom::element_type::STRING:
            append_json_escaped(out, elem.get_string().value());
            break;
        case simdjson::dom::element_type::INT64:
            out.append(fmt::format("{}", elem.get_int64().value()));
            break;
        case simdjson::dom::element_type::UINT64:
            out.append(fmt::format("{}", elem.get_uint64().value()));
            break;
        case simdjson::dom::element_type::DOUBLE:
            out.append(fmt::format("{}", elem.get_double().value()));
            break;
        case simdjson::dom::element_type::BOOL:
            out.append(elem.get_bool().value() ? "true" : "false");
            break;
        case simdjson::dom::element_type::NULL_VALUE:
            out.append("null");
            break;
        default:
            out.append("null");
            break;
    }
}

[[nodiscard]] std::string dom_to_json(simdjson::dom::element elem) {
    std::string out;
    serialize_dom_element(out, elem);
    return out;
}

[[nodiscard]] std::string make_openai_error(std::string_view message, std::string_view type = "invalid_request_error") {
    return fmt::format("{{\"error\":{{\"message\":{},\"type\":{},\"param\":null,\"code\":null}}}}",
                       json_quote(message), json_quote(type));
}

[[nodiscard]] std::string make_anthropic_error(std::string_view message, std::string_view type = "invalid_request_error") {
    return fmt::format("{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
                       json_quote(type), json_quote(message));
}

// Parse a data URI ("data:image/png;base64,AAAA...") or HTTP(S) URL into ImagePayload
[[nodiscard]] ImagePayload parse_image_url_payload(std::string_view url) {
    ImagePayload payload;
    if (url.starts_with("data:")) {
        payload.source_type = ImagePayload::SourceType::Base64;
        const size_t comma = url.find(',');
        if (comma != std::string_view::npos) {
            std::string_view meta = url.substr(5, comma - 5);
            const size_t semi = meta.find(';');
            payload.media_type = std::string(semi != std::string_view::npos ? meta.substr(0, semi) : meta);
            payload.data = std::string(url.substr(comma + 1));
        } else {
            payload.data = std::string(url);
        }
    } else {
        payload.source_type = ImagePayload::SourceType::Url;
        payload.data = std::string(url);
    }
    return payload;
}

[[nodiscard]] std::string map_anthropic_stop_reason(std::string_view finish_reason) {
    if (finish_reason == "length" || finish_reason == "max_tokens") return "max_tokens";
    if (finish_reason == "tool_calls" || finish_reason == "tool_use") return "tool_use";
    if (finish_reason == "stop_sequence") return "stop_sequence";
    return "end_turn";
}

[[nodiscard]] std::string http_reason_phrase(uint32_t code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

// Parse optional response_format object (OpenAI & Anthropic output_config.format)
[[nodiscard]] Status parse_response_format(
    simdjson::dom::element rf_elem,
    const std::shared_ptr<const VocabGrammarIndex>& grammar_index,
    GenerationRequest& req)
{
    if (rf_elem.type() != simdjson::dom::element_type::OBJECT) {
        return make_error(ErrorCode::InvalidArgument, "response_format must be a JSON object");
    }
    simdjson::dom::object rf = rf_elem.get_object().value();
    std::string_view rf_type;
    if (rf["type"].get_string().get(rf_type) != simdjson::SUCCESS) {
        return make_error(ErrorCode::InvalidArgument, "response_format missing 'type' field");
    }

    if (rf_type == "text") {
        req.response_format.type = ResponseFormatType::Text;
        return {};
    }
    if (rf_type == "json_object") {
        req.response_format.type = ResponseFormatType::JsonObject;
        if (grammar_index) {
            auto g = CompiledGrammar::from_json(grammar_index);
            if (!g) return std::unexpected(g.error());
            req.compiled_grammar = std::move(*g);
        }
        return {};
    }
    if (rf_type == "json_schema") {
        req.response_format.type = ResponseFormatType::JsonSchema;
        simdjson::dom::element schema_el;
        // Support both OpenAI nested {"type":"json_schema","json_schema":{"name":...,"schema":{...}}}
        // and Anthropic flat {"type":"json_schema","schema":{...}}
        if (simdjson::dom::object js_obj;
            rf["json_schema"].get_object().get(js_obj) == simdjson::SUCCESS) {
            if (std::string_view nm; js_obj["name"].get_string().get(nm) == simdjson::SUCCESS) {
                req.response_format.schema_name = std::string(nm);
            }
            if (bool strict_v = true; js_obj["strict"].get_bool().get(strict_v) == simdjson::SUCCESS) {
                req.response_format.strict = strict_v;
            }
            if (js_obj["schema"].get(schema_el) != simdjson::SUCCESS) {
                return make_error(ErrorCode::InvalidArgument,
                                  "response_format.json_schema missing 'schema' field");
            }
        } else if (rf["schema"].get(schema_el) != simdjson::SUCCESS) {
            return make_error(ErrorCode::InvalidArgument,
                              "response_format of type 'json_schema' missing 'schema'");
        }
        req.response_format.schema_json = dom_to_json(schema_el);
        if (grammar_index) {
            auto g = CompiledGrammar::from_json_schema(grammar_index, req.response_format.schema_json);
            if (!g) return std::unexpected(g.error());
            req.compiled_grammar = std::move(*g);
        }
        return {};
    }

    return make_error(ErrorCode::InvalidArgument,
                      fmt::format("Unsupported response_format.type: '{}'", rf_type));
}

// Parse optional varloop / num_passes (N in [1..10])
[[nodiscard]] Status parse_varloop_passes(simdjson::dom::object root, GenerationRequest& req) {
    auto extract = [&](simdjson::dom::element el) -> Status {
        if (int64_t iv = 0; el.get_int64().get(iv) == simdjson::SUCCESS) {
            if (iv < 1 || iv > 10) {
                return make_error(ErrorCode::InvalidArgument,
                                  fmt::format("varloop must be in [1..10], got {}", iv));
            }
            req.varloop_passes = static_cast<uint32_t>(iv);
            return {};
        }
        return make_error(ErrorCode::InvalidArgument, "varloop must be an integer in [1..10]");
    };

    for (const char* key : {"varloop", "varloop_passes", "num_passes"}) {
        if (simdjson::dom::element el; root[key].get(el) == simdjson::SUCCESS) {
            return extract(el);
        }
    }
    if (simdjson::dom::object eb; root["extra_body"].get_object().get(eb) == simdjson::SUCCESS) {
        for (const char* key : {"varloop", "varloop_passes", "num_passes"}) {
            if (simdjson::dom::element el; eb[key].get(el) == simdjson::SUCCESS) {
                return extract(el);
            }
        }
    }
    return {};
}

// Parse optional reasoning_effort (string or numeric in [0.0, 0.99])
void parse_reasoning_effort(
    simdjson::dom::object root,
    ChatTemplateOptions& tmpl_opts,
    GenerationRequest& req)
{
    simdjson::dom::element el;
    if (root["reasoning_effort"].get(el) != simdjson::SUCCESS) {
        if (simdjson::dom::object eb;
            root["extra_body"].get_object().get(eb) == simdjson::SUCCESS) {
            if (eb["reasoning_effort"].get(el) != simdjson::SUCCESS) return;
        } else {
            return;
        }
    }
    if (std::string_view sv; el.get_string().get(sv) == simdjson::SUCCESS) {
        tmpl_opts.reasoning_effort_name = std::string(sv);
        req.reasoning_effort = std::string(sv);
    } else if (double dv = 0.0; el.get_double().get(dv) == simdjson::SUCCESS) {
        tmpl_opts.reasoning_effort_value = dv;
        req.reasoning_effort = fmt::format("{}", dv);
    } else if (int64_t iv = 0; el.get_int64().get(iv) == simdjson::SUCCESS) {
        tmpl_opts.reasoning_effort_value = static_cast<double>(iv);
        req.reasoning_effort = fmt::format("{}", iv);
    }
}

void parse_common_sampling(simdjson::dom::object root, GenerationRequest& req) {
    if (uint64_t mt = 0; root["max_completion_tokens"].get_uint64().get(mt) == simdjson::SUCCESS) {
        req.max_tokens = static_cast<uint32_t>(mt);
    } else if (root["max_tokens"].get_uint64().get(mt) == simdjson::SUCCESS) {
        req.max_tokens = static_cast<uint32_t>(mt);
    }
    if (double temp = 1.0; root["temperature"].get_double().get(temp) == simdjson::SUCCESS) {
        req.temperature = static_cast<float>(temp);
    } else if (int64_t ti = 1; root["temperature"].get_int64().get(ti) == simdjson::SUCCESS) {
        req.temperature = static_cast<float>(ti);
    }
    if (double tp = 1.0; root["top_p"].get_double().get(tp) == simdjson::SUCCESS) {
        req.top_p = static_cast<float>(tp);
    } else if (int64_t tpi = 1; root["top_p"].get_int64().get(tpi) == simdjson::SUCCESS) {
        req.top_p = static_cast<float>(tpi);
    }
    if (int64_t tk = 0; root["top_k"].get_int64().get(tk) == simdjson::SUCCESS) {
        req.top_k = static_cast<int32_t>(tk);
    }
    if (uint64_t sd = 0; root["seed"].get_uint64().get(sd) == simdjson::SUCCESS) {
        req.seed = sd;
    }
    if (bool st = false; root["stream"].get_bool().get(st) == simdjson::SUCCESS) {
        req.stream = st;
    }
    if (simdjson::dom::object so;
        root["stream_options"].get_object().get(so) == simdjson::SUCCESS) {
        if (bool iu = false; so["include_usage"].get_bool().get(iu) == simdjson::SUCCESS) {
            req.include_usage = iu;
        }
    }
    // OpenAI "stop" or Anthropic "stop_sequences"
    for (const char* key : {"stop", "stop_sequences"}) {
        if (simdjson::dom::element sel; root[key].get(sel) == simdjson::SUCCESS) {
            if (std::string_view s; sel.get_string().get(s) == simdjson::SUCCESS) {
                req.stop_sequences.emplace_back(s);
            } else if (simdjson::dom::array arr; sel.get_array().get(arr) == simdjson::SUCCESS) {
                for (auto item : arr) {
                    if (std::string_view s; item.get_string().get(s) == simdjson::SUCCESS) {
                        req.stop_sequences.emplace_back(s);
                    }
                }
            }
        }
    }
}

} // namespace

// -----------------------------------------------------------------------------
// HttpRouter::Impl
// -----------------------------------------------------------------------------
struct HttpRouter::Impl {
    std::shared_ptr<InferenceBackend> backend;
    std::shared_ptr<const Tokenizer> tokenizer;
    std::shared_ptr<const VocabGrammarIndex> grammar_index;

    void handle_models(HttpStreamWriter& writer) const {
        auto models = backend->list_models();
        std::string out = "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < models.size(); ++i) {
            if (i > 0) out.push_back(',');
            const ModelInfo& m = models[i];
            out.append(fmt::format(
                "{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":{},"
                "\"max_context_length\":{},\"supports_vision\":{},\"supports_tools\":{},"
                "\"supports_varloop\":{}}}",
                json_quote(m.id), m.created, json_quote(m.owned_by),
                m.max_context_length,
                m.supports_vision ? "true" : "false",
                m.supports_tools ? "true" : "false",
                m.supports_varloop ? "true" : "false"));
        }
        out.append("]}");
        writer.send_response(200, "application/json", out);
    }

    void handle_health(HttpStreamWriter& writer) const {
        const HealthStatus h = backend->get_health();
        std::string out = fmt::format(
            "{{\"status\":{},\"healthy\":{},\"model\":{},\"precision_profile\":{},"
            "\"thermal_state\":{},\"active_streams\":{},\"uptime_seconds\":{}}}",
            json_quote(h.status),
            h.healthy ? "true" : "false",
            json_quote(h.model_id),
            json_quote(HttpRouter::precision_profile_name(h.precision_profile)),
            json_quote(HttpRouter::thermal_state_name(h.thermal_state)),
            h.active_streams,
            h.uptime_seconds);
        writer.send_response(h.healthy ? 200u : 503u, "application/json", out);
    }

    void handle_metrics(const HttpRequest& req, HttpStreamWriter& writer) const {
        const MetricsSnapshot m = backend->get_metrics();
        const uint64_t radix_total = m.radix_cache_hit_tokens + m.radix_cache_miss_tokens;
        const double hit_ratio = (radix_total > 0)
                                     ? (static_cast<double>(m.radix_cache_hit_tokens) /
                                        static_cast<double>(radix_total))
                                     : 0.0;

        const bool want_prom =
            req.target.find("format=prometheus") != std::string::npos ||
            req.header("accept").find("text/plain") != std::string_view::npos;

        if (want_prom) {
            std::string out;
            out.reserve(1024);
            out.append("# HELP octoling_decode_tokens_per_second Current decode throughput.\n");
            out.append("# TYPE octoling_decode_tokens_per_second gauge\n");
            out.append(fmt::format("octoling_decode_tokens_per_second {:.3f}\n", m.decode_tok_per_sec));
            out.append("# TYPE octoling_prefill_tokens_per_second gauge\n");
            out.append(fmt::format("octoling_prefill_tokens_per_second {:.3f}\n", m.prefill_tok_per_sec));
            out.append("# TYPE octoling_ttft_ms_avg gauge\n");
            out.append(fmt::format("octoling_ttft_ms_avg {:.3f}\n", m.avg_ttft_ms));
            out.append("# TYPE octoling_ttft_ms_p99 gauge\n");
            out.append(fmt::format("octoling_ttft_ms_p99 {:.3f}\n", m.p99_ttft_ms));
            out.append("# TYPE octoling_active_streams gauge\n");
            out.append(fmt::format("octoling_active_streams {}\n", m.active_streams));
            out.append("# TYPE octoling_requests_total counter\n");
            out.append(fmt::format("octoling_requests_total {}\n", m.total_requests));
            out.append("# TYPE octoling_prompt_tokens_total counter\n");
            out.append(fmt::format("octoling_prompt_tokens_total {}\n", m.total_prompt_tokens));
            out.append("# TYPE octoling_completion_tokens_total counter\n");
            out.append(fmt::format("octoling_completion_tokens_total {}\n", m.total_completion_tokens));
            out.append("# TYPE octoling_thermal_state gauge\n");
            out.append(fmt::format("octoling_thermal_state {}\n", static_cast<uint32_t>(m.thermal_state)));
            out.append("# TYPE octoling_radix_cache_hit_tokens_total counter\n");
            out.append(fmt::format("octoling_radix_cache_hit_tokens_total {}\n", m.radix_cache_hit_tokens));
            out.append("# TYPE octoling_radix_cache_miss_tokens_total counter\n");
            out.append(fmt::format("octoling_radix_cache_miss_tokens_total {}\n", m.radix_cache_miss_tokens));
            out.append("# TYPE octoling_radix_cache_hit_ratio gauge\n");
            out.append(fmt::format("octoling_radix_cache_hit_ratio {:.6f}\n", hit_ratio));
            out.append("# TYPE octoling_radix_cache_used_bytes gauge\n");
            out.append(fmt::format("octoling_radix_cache_used_bytes {}\n", m.radix_cache_used_bytes));
            out.append("# TYPE octoling_radix_cache_capacity_bytes gauge\n");
            out.append(fmt::format("octoling_radix_cache_capacity_bytes {}\n", m.radix_cache_capacity_bytes));
            out.append("# TYPE octoling_dspark_acceptance_rate gauge\n");
            out.append(fmt::format("octoling_dspark_acceptance_rate {:.4f}\n", m.dspark_acceptance_rate));
            out.append("# TYPE octoling_grammar_bypass_total counter\n");
            out.append(fmt::format("octoling_grammar_bypass_total {}\n", m.grammar_bypass_count));
            writer.send_response(200, "text/plain; version=0.0.4; charset=utf-8", out);
            return;
        }

        std::string out = fmt::format(
            "{{"
            "\"decode_tok_per_sec\":{:.3f},"
            "\"prefill_tok_per_sec\":{:.3f},"
            "\"avg_ttft_ms\":{:.3f},"
            "\"p99_ttft_ms\":{:.3f},"
            "\"active_streams\":{},"
            "\"total_requests\":{},"
            "\"total_prompt_tokens\":{},"
            "\"total_completion_tokens\":{},"
            "\"thermal_state\":{},"
            "\"radix_cache\":{{"
                "\"hit_tokens\":{},"
                "\"miss_tokens\":{},"
                "\"hit_ratio\":{:.6f},"
                "\"used_bytes\":{},"
                "\"capacity_bytes\":{}"
            "}},"
            "\"dspark_acceptance_rate\":{:.4f},"
            "\"grammar_bypass_count\":{}"
            "}}",
            m.decode_tok_per_sec, m.prefill_tok_per_sec, m.avg_ttft_ms, m.p99_ttft_ms,
            m.active_streams, m.total_requests, m.total_prompt_tokens, m.total_completion_tokens,
            json_quote(HttpRouter::thermal_state_name(m.thermal_state)),
            m.radix_cache_hit_tokens, m.radix_cache_miss_tokens, hit_ratio,
            m.radix_cache_used_bytes, m.radix_cache_capacity_bytes,
            m.dspark_acceptance_rate, m.grammar_bypass_count);
        writer.send_response(200, "application/json", out);
    }

    // -------------------------------------------------------------------------
    // OpenAI POST /v1/chat/completions
    // -------------------------------------------------------------------------
    void handle_openai_chat(const HttpRequest& req, HttpStreamWriter& writer) const {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(req.body.data(), req.body.size());
        simdjson::dom::element doc;
        if (auto err = parser.parse(padded).get(doc); err || doc.type() != simdjson::dom::element_type::OBJECT) {
            writer.send_response(400, "application/json",
                                 make_openai_error("Request body must be a valid JSON object"));
            return;
        }
        simdjson::dom::object root = doc.get_object().value();

        GenerationRequest gen;
        gen.request_id = make_id("chatcmpl");
        gen.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        writer.bind_cancel_flag(gen.cancel_flag);
        if (std::string_view m; root["model"].get_string().get(m) == simdjson::SUCCESS) {
            gen.model = std::string(m);
        }
        parse_common_sampling(root, gen);

        if (auto st = parse_varloop_passes(root, gen); !st) {
            writer.send_response(400, "application/json", make_openai_error(st.error().message));
            return;
        }

        ChatTemplateOptions tmpl_opts;
        parse_reasoning_effort(root, tmpl_opts, gen);

        // Parse tools
        if (simdjson::dom::array tarr; root["tools"].get_array().get(tarr) == simdjson::SUCCESS) {
            for (auto tel : tarr) {
                if (tel.type() != simdjson::dom::element_type::OBJECT) continue;
                simdjson::dom::object tobj = tel.get_object().value();
                ToolDefinition td;
                if (std::string_view ty; tobj["type"].get_string().get(ty) == simdjson::SUCCESS) {
                    td.type = std::string(ty);
                }
                simdjson::dom::object fn_obj;
                if (tobj["function"].get_object().get(fn_obj) == simdjson::SUCCESS) {
                    if (std::string_view nm; fn_obj["name"].get_string().get(nm) == simdjson::SUCCESS) {
                        td.name = std::string(nm);
                    }
                    if (std::string_view ds; fn_obj["description"].get_string().get(ds) == simdjson::SUCCESS) {
                        td.description = std::string(ds);
                    }
                    if (simdjson::dom::element pel; fn_obj["parameters"].get(pel) == simdjson::SUCCESS) {
                        td.parameters_json = dom_to_json(pel);
                    }
                }
                if (!td.name.empty()) tmpl_opts.tools.push_back(std::move(td));
            }
        }

        // Parse response_format / json_schema
        if (simdjson::dom::element rfel; root["response_format"].get(rfel) == simdjson::SUCCESS) {
            if (auto st = parse_response_format(rfel, grammar_index, gen); !st) {
                writer.send_response(400, "application/json", make_openai_error(st.error().message));
                return;
            }
        }

        // Parse messages
        simdjson::dom::array marr;
        if (root["messages"].get_array().get(marr) != simdjson::SUCCESS) {
            writer.send_response(400, "application/json",
                                 make_openai_error("Missing required 'messages' array"));
            return;
        }

        std::vector<ChatMessage> messages;
        for (auto mel : marr) {
            if (mel.type() != simdjson::dom::element_type::OBJECT) {
                writer.send_response(400, "application/json",
                                     make_openai_error("Each message must be a JSON object"));
                return;
            }
            simdjson::dom::object mobj = mel.get_object().value();
            ChatMessage cm;
            std::string_view role_sv;
            if (mobj["role"].get_string().get(role_sv) != simdjson::SUCCESS) {
                writer.send_response(400, "application/json",
                                     make_openai_error("Message missing 'role'"));
                return;
            }
            // Map OpenAI "developer" role to "system"
            cm.role = (role_sv == "developer") ? std::string("system") : std::string(role_sv);

            if (std::string_view nm; mobj["name"].get_string().get(nm) == simdjson::SUCCESS) {
                cm.name = std::string(nm);
            }
            if (std::string_view tcid; mobj["tool_call_id"].get_string().get(tcid) == simdjson::SUCCESS) {
                cm.tool_call_id = std::string(tcid);
            }
            if (std::string_view rc; mobj["reasoning_content"].get_string().get(rc) == simdjson::SUCCESS) {
                cm.reasoning_content = std::string(rc);
            }

            if (simdjson::dom::element cel; mobj["content"].get(cel) == simdjson::SUCCESS) {
                if (std::string_view cstr; cel.get_string().get(cstr) == simdjson::SUCCESS) {
                    cm.content = std::string(cstr);
                } else if (simdjson::dom::array carr; cel.get_array().get(carr) == simdjson::SUCCESS) {
                    for (auto pel : carr) {
                        if (std::string_view pstr; pel.get_string().get(pstr) == simdjson::SUCCESS) {
                            cm.parts.push_back(ContentPart{.type = ContentPart::Type::Text,
                                                           .text = std::string(pstr)});
                            continue;
                        }
                        if (pel.type() != simdjson::dom::element_type::OBJECT) continue;
                        simdjson::dom::object pobj = pel.get_object().value();
                        std::string_view ptype = "text";
                        (void)pobj["type"].get_string().get(ptype);
                        if (ptype == "text" || ptype == "input_text") {
                            std::string_view txt;
                            (void)pobj["text"].get_string().get(txt);
                            cm.parts.push_back(ContentPart{.type = ContentPart::Type::Text,
                                                           .text = std::string(txt)});
                        } else if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
                            std::string_view url_sv;
                            if (simdjson::dom::object iu;
                                pobj["image_url"].get_object().get(iu) == simdjson::SUCCESS) {
                                (void)iu["url"].get_string().get(url_sv);
                            } else if (pobj["image_url"].get_string().get(url_sv) != simdjson::SUCCESS) {
                                (void)pobj["url"].get_string().get(url_sv);
                            }
                            ImagePayload img = parse_image_url_payload(url_sv);
                            ContentPart cp;
                            cp.type = ContentPart::Type::Image;
                            cp.media_type = img.media_type;
                            if (img.source_type == ImagePayload::SourceType::Base64) {
                                cp.image_base64 = img.data;
                            } else {
                                cp.image_url = img.data;
                            }
                            cm.parts.push_back(std::move(cp));
                            gen.images.push_back(std::move(img));
                        } else {
                            writer.send_response(
                                400, "application/json",
                                make_openai_error(fmt::format("Unsupported content part type '{}'", ptype)));
                            return;
                        }
                    }
                }
            }

            if (simdjson::dom::array tcarr;
                mobj["tool_calls"].get_array().get(tcarr) == simdjson::SUCCESS) {
                for (auto tcel : tcarr) {
                    if (tcel.type() != simdjson::dom::element_type::OBJECT) continue;
                    simdjson::dom::object tcobj = tcel.get_object().value();
                    ToolCall tc;
                    if (std::string_view tid; tcobj["id"].get_string().get(tid) == simdjson::SUCCESS) {
                        tc.id = std::string(tid);
                    }
                    if (simdjson::dom::object fn;
                        tcobj["function"].get_object().get(fn) == simdjson::SUCCESS) {
                        if (std::string_view nm; fn["name"].get_string().get(nm) == simdjson::SUCCESS) {
                            tc.name = std::string(nm);
                        }
                        if (simdjson::dom::element ael; fn["arguments"].get(ael) == simdjson::SUCCESS) {
                            if (std::string_view astr; ael.get_string().get(astr) == simdjson::SUCCESS) {
                                tc.arguments_json = std::string(astr);
                            } else {
                                tc.arguments_json = dom_to_json(ael);
                            }
                        }
                    }
                    cm.tool_calls.push_back(std::move(tc));
                }
            }

            messages.push_back(std::move(cm));
        }

        // Render chat template & encode prompt tokens
        auto rendered_res = tokenizer->render_chat_template(messages, tmpl_opts);
        if (!rendered_res) {
            writer.send_response(400, "application/json",
                                 make_openai_error(rendered_res.error().message));
            return;
        }
        gen.rendered_prompt = std::move(*rendered_res);
        gen.prompt_tokens = tokenizer->encode(gen.rendered_prompt, true);

        const int64_t created = unix_timestamp_sec();
        const uint32_t prompt_tok_cnt = static_cast<uint32_t>(gen.prompt_tokens.size());

        if (!gen.stream) {
            std::string acc_text;
            std::string acc_reasoning;
            std::vector<ToolCall> acc_tools;
            std::string finish_reason = "stop";
            std::string error_msg;
            bool backend_error = false;
            uint32_t comp_tokens = 0;

            backend->generate(gen, [&](const StreamChunk& ch) -> bool {
                if (ch.finish_reason == "error" || !ch.error_message.empty()) {
                    backend_error = true;
                    error_msg = ch.error_message.empty() ? "Backend generation error" : ch.error_message;
                    return false;
                }
                if (!ch.reasoning_text.empty()) acc_reasoning.append(ch.reasoning_text);
                if (!ch.text.empty()) acc_text.append(ch.text);
                if (ch.tool_call.has_value()) acc_tools.push_back(*ch.tool_call);
                if (ch.completion_tokens > 0) comp_tokens = ch.completion_tokens;
                else if (!ch.is_final && (ch.token_id >= 0 || !ch.text.empty() || !ch.reasoning_text.empty())) {
                    ++comp_tokens;
                }
                if (ch.is_final && !ch.finish_reason.empty()) {
                    finish_reason = ch.finish_reason;
                }
                return !gen.is_cancelled();
            });

            if (backend_error) {
                writer.send_response(500, "application/json",
                                     make_openai_error(error_msg, "server_error"));
                return;
            }

            // Build OpenAI chat.completion response
            std::string msg_json = "{\"role\":\"assistant\",\"content\":";
            if (acc_text.empty() && !acc_tools.empty()) {
                msg_json.append("null");
            } else {
                append_json_escaped(msg_json, acc_text);
            }
            if (!acc_reasoning.empty()) {
                msg_json.append(",\"reasoning_content\":");
                append_json_escaped(msg_json, acc_reasoning);
            }
            if (!acc_tools.empty()) {
                msg_json.append(",\"tool_calls\":[");
                for (size_t i = 0; i < acc_tools.size(); ++i) {
                    if (i > 0) msg_json.push_back(',');
                    const ToolCall& tc = acc_tools[i];
                    msg_json.append(fmt::format(
                        "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                        json_quote(tc.id.empty() ? fmt::format("call_{}", i + 1) : tc.id),
                        json_quote(tc.name),
                        json_quote(tc.arguments_json.empty() ? "{}" : tc.arguments_json)));
                }
                msg_json.push_back(']');
            }
            msg_json.push_back('}');

            std::string resp = fmt::format(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},"
                "\"choices\":[{{\"index\":0,\"message\":{},\"finish_reason\":{}}}],"
                "\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_quote(gen.request_id), created, json_quote(gen.model),
                msg_json, json_quote(finish_reason),
                prompt_tok_cnt, comp_tokens, prompt_tok_cnt + comp_tokens);
            writer.send_response(200, "application/json", resp);
            return;
        }

        // Streaming OpenAI SSE
        if (!writer.begin_sse(200)) {
            gen.cancel_flag->store(true, std::memory_order_relaxed);
            return;
        }

        // Initial assistant role chunk
        {
            std::string init_ev = fmt::format(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},"
                "\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
                json_quote(gen.request_id), created, json_quote(gen.model));
            if (!writer.write_sse_chunk(init_ev)) {
                gen.cancel_flag->store(true, std::memory_order_relaxed);
                writer.finish_sse();
                return;
            }
        }

        uint32_t comp_tokens = 0;
        uint32_t tool_idx = 0;
        bool sent_final = false;
        bool backend_error = false;

        backend->generate(gen, [&](const StreamChunk& ch) -> bool {
            if (gen.is_cancelled()) return false;

            if (ch.finish_reason == "error" || !ch.error_message.empty()) {
                backend_error = true;
                const std::string emsg =
                    ch.error_message.empty() ? "Backend generation error" : ch.error_message;
                (void)writer.write_sse_chunk(
                    fmt::format("data: {}\n\n", make_openai_error(emsg, "server_error")));
                return false;
            }

            if (ch.completion_tokens > 0) comp_tokens = ch.completion_tokens;
            else if (!ch.is_final && (ch.token_id >= 0 || !ch.text.empty() || !ch.reasoning_text.empty())) {
                ++comp_tokens;
            }

            if (!ch.reasoning_text.empty() || !ch.text.empty() || ch.tool_call.has_value()) {
                std::string delta = "{";
                bool first = true;
                if (!ch.reasoning_text.empty()) {
                    delta.append("\"reasoning_content\":");
                    append_json_escaped(delta, ch.reasoning_text);
                    first = false;
                }
                if (!ch.text.empty()) {
                    if (!first) delta.push_back(',');
                    delta.append("\"content\":");
                    append_json_escaped(delta, ch.text);
                    first = false;
                }
                if (ch.tool_call.has_value()) {
                    if (!first) delta.push_back(',');
                    const ToolCall& tc = *ch.tool_call;
                    const uint32_t idx = tool_idx++;
                    const std::string tcid = tc.id.empty() ? fmt::format("call_{}", idx + 1) : tc.id;
                    delta.append(fmt::format(
                        "\"tool_calls\":[{{\"index\":{},\"id\":{},\"type\":\"function\","
                        "\"function\":{{\"name\":{},\"arguments\":{}}}}}]",
                        idx,
                        json_quote(tcid),
                        json_quote(tc.name),
                        json_quote(tc.arguments_json.empty() ? "{}" : tc.arguments_json)));
                }
                delta.push_back('}');

                std::string ev = fmt::format(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},"
                    "\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":null}}]}}\n\n",
                    json_quote(gen.request_id), created, json_quote(gen.model), delta);
                if (!writer.write_sse_chunk(ev)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
            }

            if (ch.is_final) {
                sent_final = true;
                const std::string fr = ch.finish_reason.empty() ? "stop" : ch.finish_reason;
                std::string fin_ev = fmt::format(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},"
                    "\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\n",
                    json_quote(gen.request_id), created, json_quote(gen.model), json_quote(fr));
                if (!writer.write_sse_chunk(fin_ev)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
            }
            return true;
        });

        if (!backend_error && !sent_final && !gen.is_cancelled()) {
            std::string fin_ev = fmt::format(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},"
                "\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n",
                json_quote(gen.request_id), created, json_quote(gen.model));
            (void)writer.write_sse_chunk(fin_ev);
        }

        if (!backend_error && gen.include_usage && !gen.is_cancelled()) {
            std::string usage_ev = fmt::format(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},"
                "\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                json_quote(gen.request_id), created, json_quote(gen.model),
                prompt_tok_cnt, comp_tokens, prompt_tok_cnt + comp_tokens);
            (void)writer.write_sse_chunk(usage_ev);
        }

        if (!backend_error && !gen.is_cancelled()) {
            (void)writer.write_sse_chunk("data: [DONE]\n\n");
        }
        writer.finish_sse();
    }

    // -------------------------------------------------------------------------
    // OpenAI POST /v1/completions
    // -------------------------------------------------------------------------
    void handle_openai_completions(const HttpRequest& req, HttpStreamWriter& writer) const {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(req.body.data(), req.body.size());
        simdjson::dom::element doc;
        if (auto err = parser.parse(padded).get(doc); err || doc.type() != simdjson::dom::element_type::OBJECT) {
            writer.send_response(400, "application/json",
                                 make_openai_error("Request body must be a valid JSON object"));
            return;
        }
        simdjson::dom::object root = doc.get_object().value();

        GenerationRequest gen;
        gen.request_id = make_id("cmpl");
        gen.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        writer.bind_cancel_flag(gen.cancel_flag);
        if (std::string_view m; root["model"].get_string().get(m) == simdjson::SUCCESS) {
            gen.model = std::string(m);
        }
        parse_common_sampling(root, gen);

        if (auto st = parse_varloop_passes(root, gen); !st) {
            writer.send_response(400, "application/json", make_openai_error(st.error().message));
            return;
        }
        if (simdjson::dom::element rfel; root["response_format"].get(rfel) == simdjson::SUCCESS) {
            if (auto st = parse_response_format(rfel, grammar_index, gen); !st) {
                writer.send_response(400, "application/json", make_openai_error(st.error().message));
                return;
            }
        }

        simdjson::dom::element pel;
        if (root["prompt"].get(pel) != simdjson::SUCCESS) {
            writer.send_response(400, "application/json",
                                 make_openai_error("Missing required 'prompt' field"));
            return;
        }
        if (std::string_view pstr; pel.get_string().get(pstr) == simdjson::SUCCESS) {
            gen.rendered_prompt = std::string(pstr);
            gen.prompt_tokens = tokenizer->encode(pstr, true);
        } else if (simdjson::dom::array parr; pel.get_array().get(parr) == simdjson::SUCCESS) {
            if (parr.size() == 0) {
                writer.send_response(400, "application/json",
                                     make_openai_error("'prompt' array must not be empty"));
                return;
            }
            const auto first_type = parr.at(0).value().type();
            if (first_type == simdjson::dom::element_type::STRING) {
                if (parr.size() > 1) {
                    writer.send_response(
                        400, "application/json",
                        make_openai_error("Multi-prompt string batching is not supported; pass a single string"));
                    return;
                }
                std::string_view s = parr.at(0).get_string().value();
                gen.rendered_prompt = std::string(s);
                gen.prompt_tokens = tokenizer->encode(s, true);
            } else {
                for (auto item : parr) {
                    int64_t tid = -1;
                    if (item.get_int64().get(tid) != simdjson::SUCCESS) {
                        writer.send_response(
                            400, "application/json",
                            make_openai_error("'prompt' array elements must all be valid token IDs"));
                        return;
                    }
                    if (tid < 0 || static_cast<uint64_t>(tid) >= ModelConfig::real_vocab_end) {
                        writer.send_response(
                            400, "application/json",
                            make_openai_error(fmt::format(
                                "Token ID {} out of valid vocabulary range [0, {})",
                                tid, ModelConfig::real_vocab_end)));
                        return;
                    }
                    gen.prompt_tokens.push_back(static_cast<TokenId>(tid));
                }
            }
        } else {
            writer.send_response(400, "application/json",
                                 make_openai_error("'prompt' must be a string or token ID array"));
            return;
        }

        const int64_t created = unix_timestamp_sec();
        const uint32_t prompt_tok_cnt = static_cast<uint32_t>(gen.prompt_tokens.size());

        if (!gen.stream) {
            std::string acc_text;
            std::string finish_reason = "stop";
            std::string error_msg;
            bool backend_error = false;
            uint32_t comp_tokens = 0;

            backend->generate(gen, [&](const StreamChunk& ch) -> bool {
                if (ch.finish_reason == "error" || !ch.error_message.empty()) {
                    backend_error = true;
                    error_msg = ch.error_message.empty() ? "Backend generation error" : ch.error_message;
                    return false;
                }
                if (!ch.text.empty()) acc_text.append(ch.text);
                if (ch.completion_tokens > 0) comp_tokens = ch.completion_tokens;
                else if (!ch.is_final && (ch.token_id >= 0 || !ch.text.empty())) ++comp_tokens;
                if (ch.is_final && !ch.finish_reason.empty()) finish_reason = ch.finish_reason;
                return !gen.is_cancelled();
            });

            if (backend_error) {
                writer.send_response(500, "application/json",
                                     make_openai_error(error_msg, "server_error"));
                return;
            }

            std::string resp = fmt::format(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},"
                "\"choices\":[{{\"text\":{},\"index\":0,\"logprobs\":null,\"finish_reason\":{}}}],"
                "\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_quote(gen.request_id), created, json_quote(gen.model),
                json_quote(acc_text), json_quote(finish_reason),
                prompt_tok_cnt, comp_tokens, prompt_tok_cnt + comp_tokens);
            writer.send_response(200, "application/json", resp);
            return;
        }

        if (!writer.begin_sse(200)) {
            gen.cancel_flag->store(true, std::memory_order_relaxed);
            return;
        }

        uint32_t comp_tokens = 0;
        bool sent_final = false;
        bool backend_error = false;

        backend->generate(gen, [&](const StreamChunk& ch) -> bool {
            if (gen.is_cancelled()) return false;
            if (ch.finish_reason == "error" || !ch.error_message.empty()) {
                backend_error = true;
                const std::string emsg =
                    ch.error_message.empty() ? "Backend generation error" : ch.error_message;
                (void)writer.write_sse_chunk(
                    fmt::format("data: {}\n\n", make_openai_error(emsg, "server_error")));
                return false;
            }
            if (ch.completion_tokens > 0) comp_tokens = ch.completion_tokens;
            else if (!ch.is_final && (ch.token_id >= 0 || !ch.text.empty())) ++comp_tokens;

            if (!ch.text.empty()) {
                std::string ev = fmt::format(
                    "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},"
                    "\"choices\":[{{\"text\":{},\"index\":0,\"logprobs\":null,\"finish_reason\":null}}]}}\n\n",
                    json_quote(gen.request_id), created, json_quote(gen.model), json_quote(ch.text));
                if (!writer.write_sse_chunk(ev)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
            }
            if (ch.is_final) {
                sent_final = true;
                const std::string fr = ch.finish_reason.empty() ? "stop" : ch.finish_reason;
                std::string ev = fmt::format(
                    "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},"
                    "\"choices\":[{{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":{}}}]}}\n\n",
                    json_quote(gen.request_id), created, json_quote(gen.model), json_quote(fr));
                if (!writer.write_sse_chunk(ev)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
            }
            return true;
        });

        if (!backend_error && !sent_final && !gen.is_cancelled()) {
            std::string ev = fmt::format(
                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},"
                "\"choices\":[{{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"stop\"}}]}}\n\n",
                json_quote(gen.request_id), created, json_quote(gen.model));
            (void)writer.write_sse_chunk(ev);
        }

        if (!backend_error && gen.include_usage && !gen.is_cancelled()) {
            std::string usage_ev = fmt::format(
                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},"
                "\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                json_quote(gen.request_id), created, json_quote(gen.model),
                prompt_tok_cnt, comp_tokens, prompt_tok_cnt + comp_tokens);
            (void)writer.write_sse_chunk(usage_ev);
        }

        if (!backend_error && !gen.is_cancelled()) {
            (void)writer.write_sse_chunk("data: [DONE]\n\n");
        }
        writer.finish_sse();
    }

    // -------------------------------------------------------------------------
    // Anthropic POST /v1/messages
    // -------------------------------------------------------------------------
    void handle_anthropic_messages(const HttpRequest& req, HttpStreamWriter& writer) const {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(req.body.data(), req.body.size());
        simdjson::dom::element doc;
        if (auto err = parser.parse(padded).get(doc); err || doc.type() != simdjson::dom::element_type::OBJECT) {
            writer.send_response(400, "application/json",
                                 make_anthropic_error("Request body must be a valid JSON object"));
            return;
        }
        simdjson::dom::object root = doc.get_object().value();

        GenerationRequest gen;
        gen.request_id = make_id("msg");
        gen.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        writer.bind_cancel_flag(gen.cancel_flag);
        if (std::string_view m; root["model"].get_string().get(m) == simdjson::SUCCESS) {
            gen.model = std::string(m);
        }

        // Anthropic requires max_tokens > 0
        uint64_t mt_val = 0;
        if (root["max_tokens"].get_uint64().get(mt_val) != simdjson::SUCCESS || mt_val == 0) {
            writer.send_response(400, "application/json",
                                 make_anthropic_error("max_tokens: Field required and must be > 0"));
            return;
        }
        parse_common_sampling(root, gen);

        if (auto st = parse_varloop_passes(root, gen); !st) {
            writer.send_response(400, "application/json", make_anthropic_error(st.error().message));
            return;
        }

        ChatTemplateOptions tmpl_opts;
        parse_reasoning_effort(root, tmpl_opts, gen);

        // Map Anthropic "thinking": {"type":"enabled","budget_tokens":...} / {"type":"disabled"}
        if (simdjson::dom::object th; root["thinking"].get_object().get(th) == simdjson::SUCCESS) {
            if (std::string_view tty; th["type"].get_string().get(tty) == simdjson::SUCCESS) {
                if (tty == "disabled") {
                    tmpl_opts.reasoning_effort_name = "none";
                    gen.reasoning_effort = "none";
                } else if (tty == "enabled" && !gen.reasoning_effort.has_value()) {
                    uint64_t budget = 4096;
                    (void)th["budget_tokens"].get_uint64().get(budget);
                    const char* eff = (budget >= 16384) ? "xhigh"
                                      : (budget >= 8192) ? "high"
                                      : (budget >= 2048) ? "medium"
                                                         : "low";
                    tmpl_opts.reasoning_effort_name = eff;
                    gen.reasoning_effort = eff;
                }
            }
        }

        // Support Anthropic output_config.format or response_format for JSON schema constraints
        if (simdjson::dom::object oc;
            root["output_config"].get_object().get(oc) == simdjson::SUCCESS) {
            if (simdjson::dom::element fmt_el; oc["format"].get(fmt_el) == simdjson::SUCCESS) {
                if (auto st = parse_response_format(fmt_el, grammar_index, gen); !st) {
                    writer.send_response(400, "application/json",
                                         make_anthropic_error(st.error().message));
                    return;
                }
            }
        } else if (simdjson::dom::element rfel;
                   root["response_format"].get(rfel) == simdjson::SUCCESS) {
            if (auto st = parse_response_format(rfel, grammar_index, gen); !st) {
                writer.send_response(400, "application/json",
                                     make_anthropic_error(st.error().message));
                return;
            }
        }

        // Parse Anthropic tools: {name, description, input_schema}
        if (simdjson::dom::array tarr; root["tools"].get_array().get(tarr) == simdjson::SUCCESS) {
            for (auto tel : tarr) {
                if (tel.type() != simdjson::dom::element_type::OBJECT) continue;
                simdjson::dom::object tobj = tel.get_object().value();
                ToolDefinition td;
                if (std::string_view nm; tobj["name"].get_string().get(nm) == simdjson::SUCCESS) {
                    td.name = std::string(nm);
                }
                if (std::string_view ds; tobj["description"].get_string().get(ds) == simdjson::SUCCESS) {
                    td.description = std::string(ds);
                }
                if (simdjson::dom::element isel; tobj["input_schema"].get(isel) == simdjson::SUCCESS) {
                    td.parameters_json = dom_to_json(isel);
                }
                if (!td.name.empty()) tmpl_opts.tools.push_back(std::move(td));
            }
        }

        std::vector<ChatMessage> messages;

        // Top-level system prompt (string or array of text blocks)
        if (simdjson::dom::element sys_el; root["system"].get(sys_el) == simdjson::SUCCESS) {
            std::string sys_text;
            if (std::string_view s; sys_el.get_string().get(s) == simdjson::SUCCESS) {
                sys_text = std::string(s);
            } else if (simdjson::dom::array sarr; sys_el.get_array().get(sarr) == simdjson::SUCCESS) {
                for (auto blk : sarr) {
                    if (blk.type() == simdjson::dom::element_type::OBJECT) {
                        if (std::string_view t;
                            blk.get_object().value()["text"].get_string().get(t) == simdjson::SUCCESS) {
                            if (!sys_text.empty()) sys_text.push_back('\n');
                            sys_text.append(t);
                        }
                    }
                }
            }
            if (!sys_text.empty()) {
                messages.push_back(ChatMessage{.role = "system", .content = std::move(sys_text)});
            }
        }

        simdjson::dom::array marr;
        if (root["messages"].get_array().get(marr) != simdjson::SUCCESS) {
            writer.send_response(400, "application/json",
                                 make_anthropic_error("Missing required 'messages' array"));
            return;
        }

        for (auto mel : marr) {
            if (mel.type() != simdjson::dom::element_type::OBJECT) {
                writer.send_response(400, "application/json",
                                     make_anthropic_error("Each message must be an object"));
                return;
            }
            simdjson::dom::object mobj = mel.get_object().value();
            std::string_view role_sv;
            if (mobj["role"].get_string().get(role_sv) != simdjson::SUCCESS) {
                writer.send_response(400, "application/json",
                                     make_anthropic_error("Message missing 'role'"));
                return;
            }

            simdjson::dom::element cel;
            if (mobj["content"].get(cel) != simdjson::SUCCESS) {
                writer.send_response(400, "application/json",
                                     make_anthropic_error("Message missing 'content'"));
                return;
            }

            if (std::string_view cstr; cel.get_string().get(cstr) == simdjson::SUCCESS) {
                messages.push_back(ChatMessage{.role = std::string(role_sv),
                                               .content = std::string(cstr)});
                continue;
            }

            if (simdjson::dom::array blocks; cel.get_array().get(blocks) == simdjson::SUCCESS) {
                // Preserve exact block ordering: flush accumulated role message before any
                // tool_result block so [{"type":"tool_result"},{"type":"text"}] renders
                // tool(result) BEFORE user(text)!
                ChatMessage cm;
                cm.role = std::string(role_sv);
                auto flush_cm = [&]() {
                    if (!cm.parts.empty() || !cm.tool_calls.empty() || cm.reasoning_content.has_value()) {
                        messages.push_back(std::move(cm));
                        cm = ChatMessage{};
                        cm.role = std::string(role_sv);
                    }
                };

                for (auto blk : blocks) {
                    if (blk.type() != simdjson::dom::element_type::OBJECT) continue;
                    simdjson::dom::object bobj = blk.get_object().value();
                    std::string_view btype;
                    if (bobj["type"].get_string().get(btype) != simdjson::SUCCESS) continue;

                    if (btype == "text") {
                        std::string_view txt;
                        (void)bobj["text"].get_string().get(txt);
                        cm.parts.push_back(ContentPart{.type = ContentPart::Type::Text,
                                                       .text = std::string(txt)});
                    } else if (btype == "thinking") {
                        std::string_view th_txt;
                        if (bobj["thinking"].get_string().get(th_txt) == simdjson::SUCCESS) {
                            if (!cm.reasoning_content.has_value()) cm.reasoning_content = "";
                            cm.reasoning_content->append(th_txt);
                        }
                    } else if (btype == "image") {
                        simdjson::dom::object src;
                        if (bobj["source"].get_object().get(src) == simdjson::SUCCESS) {
                            std::string_view stype;
                            (void)src["type"].get_string().get(stype);
                            ImagePayload img;
                            ContentPart cp;
                            cp.type = ContentPart::Type::Image;
                            if (stype == "base64") {
                                img.source_type = ImagePayload::SourceType::Base64;
                                if (std::string_view mt; src["media_type"].get_string().get(mt) == simdjson::SUCCESS) {
                                    img.media_type = std::string(mt);
                                    cp.media_type = std::string(mt);
                                }
                                if (std::string_view dt; src["data"].get_string().get(dt) == simdjson::SUCCESS) {
                                    img.data = std::string(dt);
                                    cp.image_base64 = std::string(dt);
                                }
                            } else {
                                img.source_type = ImagePayload::SourceType::Url;
                                if (std::string_view u; src["url"].get_string().get(u) == simdjson::SUCCESS) {
                                    img.data = std::string(u);
                                    cp.image_url = std::string(u);
                                }
                            }
                            cm.parts.push_back(std::move(cp));
                            gen.images.push_back(std::move(img));
                        }
                    } else if (btype == "tool_use") {
                        ToolCall tc;
                        if (std::string_view tid; bobj["id"].get_string().get(tid) == simdjson::SUCCESS) {
                            tc.id = std::string(tid);
                        }
                        if (std::string_view nm; bobj["name"].get_string().get(nm) == simdjson::SUCCESS) {
                            tc.name = std::string(nm);
                        }
                        if (simdjson::dom::element inp; bobj["input"].get(inp) == simdjson::SUCCESS) {
                            tc.arguments_json = dom_to_json(inp);
                        } else {
                            tc.arguments_json = "{}";
                        }
                        cm.tool_calls.push_back(std::move(tc));
                    } else if (btype == "tool_result") {
                        flush_cm();
                        ChatMessage tr;
                        tr.role = "tool";
                        if (std::string_view tuid;
                            bobj["tool_use_id"].get_string().get(tuid) == simdjson::SUCCESS) {
                            tr.tool_call_id = std::string(tuid);
                        }
                        if (simdjson::dom::element trc; bobj["content"].get(trc) == simdjson::SUCCESS) {
                            if (std::string_view s; trc.get_string().get(s) == simdjson::SUCCESS) {
                                tr.content = std::string(s);
                            } else {
                                tr.content = dom_to_json(trc);
                            }
                        }
                        messages.push_back(std::move(tr));
                    }
                }
                flush_cm();
            }
        }

        auto rendered_res = tokenizer->render_chat_template(messages, tmpl_opts);
        if (!rendered_res) {
            writer.send_response(400, "application/json",
                                 make_anthropic_error(rendered_res.error().message));
            return;
        }
        gen.rendered_prompt = std::move(*rendered_res);
        gen.prompt_tokens = tokenizer->encode(gen.rendered_prompt, true);
        const uint32_t input_tokens = static_cast<uint32_t>(gen.prompt_tokens.size());

        if (!gen.stream) {
            std::string acc_thinking;
            std::string acc_text;
            std::vector<ToolCall> acc_tools;
            std::string finish_reason = "stop";
            std::string error_msg;
            bool backend_error = false;
            uint32_t output_tokens = 0;

            backend->generate(gen, [&](const StreamChunk& ch) -> bool {
                if (ch.finish_reason == "error" || !ch.error_message.empty()) {
                    backend_error = true;
                    error_msg = ch.error_message.empty() ? "Backend generation error" : ch.error_message;
                    return false;
                }
                if (!ch.reasoning_text.empty()) acc_thinking.append(ch.reasoning_text);
                if (!ch.text.empty()) acc_text.append(ch.text);
                if (ch.tool_call.has_value()) acc_tools.push_back(*ch.tool_call);
                if (ch.completion_tokens > 0) output_tokens = ch.completion_tokens;
                else if (!ch.is_final && (ch.token_id >= 0 || !ch.text.empty() || !ch.reasoning_text.empty())) {
                    ++output_tokens;
                }
                if (ch.is_final && !ch.finish_reason.empty()) finish_reason = ch.finish_reason;
                return !gen.is_cancelled();
            });

            if (backend_error) {
                writer.send_response(500, "application/json",
                                     make_anthropic_error(error_msg, "api_error"));
                return;
            }

            std::string content_arr = "[";
            bool first_blk = true;
            if (!acc_thinking.empty()) {
                content_arr.append(fmt::format("{{\"type\":\"thinking\",\"thinking\":{}}}",
                                               json_quote(acc_thinking)));
                first_blk = false;
            }
            if (!acc_text.empty() || (acc_thinking.empty() && acc_tools.empty())) {
                if (!first_blk) content_arr.push_back(',');
                content_arr.append(fmt::format("{{\"type\":\"text\",\"text\":{}}}",
                                               json_quote(acc_text)));
                first_blk = false;
            }
            for (size_t i = 0; i < acc_tools.size(); ++i) {
                if (!first_blk) content_arr.push_back(',');
                first_blk = false;
                const ToolCall& tc = acc_tools[i];
                // Validate tool_use.input is a valid JSON object (fallback "{}" if truncated/malformed)
                std::string safe_input = "{}";
                if (!tc.arguments_json.empty()) {
                    if (auto canon = Tokenizer::canonicalize_json(tc.arguments_json);
                        canon && !canon->empty() && canon->front() == '{') {
                        safe_input = std::move(*canon);
                    }
                }
                content_arr.append(fmt::format(
                    "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{}}}",
                    json_quote(tc.id.empty() ? fmt::format("toolu_{}", i + 1) : tc.id),
                    json_quote(tc.name),
                    safe_input));
            }
            content_arr.push_back(']');

            std::string stop_reason = map_anthropic_stop_reason(
                (!acc_tools.empty() && finish_reason == "stop") ? std::string_view("tool_use")
                                                                : std::string_view(finish_reason));

            std::string resp = fmt::format(
                "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},"
                "\"content\":{},\"stop_reason\":{},\"stop_sequence\":null,"
                "\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}",
                json_quote(gen.request_id), json_quote(gen.model),
                content_arr, json_quote(stop_reason),
                input_tokens, output_tokens);
            writer.send_response(200, "application/json", resp);
            return;
        }

        // Streaming Anthropic SSE (message_start -> content_block_start/delta/stop -> message_delta -> message_stop)
        if (!writer.begin_sse(200)) {
            gen.cancel_flag->store(true, std::memory_order_relaxed);
            return;
        }

        {
            std::string msg_start = fmt::format(
                "event: message_start\n"
                "data: {{\"type\":\"message_start\",\"message\":{{"
                "\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"content\":[],"
                "\"model\":{},\"stop_reason\":null,\"stop_sequence\":null,"
                "\"usage\":{{\"input_tokens\":{},\"output_tokens\":0}}}}}}\n\n",
                json_quote(gen.request_id), json_quote(gen.model), input_tokens);
            if (!writer.write_sse_chunk(msg_start)) {
                gen.cancel_flag->store(true, std::memory_order_relaxed);
                writer.finish_sse();
                return;
            }
        }

        enum class ActiveBlock { None, Thinking, Text };
        ActiveBlock active_blk = ActiveBlock::None;
        uint32_t next_block_idx = 0;
        uint32_t cur_block_idx = 0;
        uint32_t output_tokens = 0;
        bool saw_tool_call = false;
        bool backend_error = false;
        std::string finish_reason = "stop";

        auto close_active_block = [&]() -> bool {
            if (active_blk == ActiveBlock::None) return true;
            std::string ev = fmt::format(
                "event: content_block_stop\n"
                "data: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n",
                cur_block_idx);
            active_blk = ActiveBlock::None;
            return writer.write_sse_chunk(ev);
        };

        auto ensure_block = [&](ActiveBlock target) -> bool {
            if (active_blk == target) return true;
            if (!close_active_block()) return false;
            cur_block_idx = next_block_idx++;
            active_blk = target;
            std::string ev;
            if (target == ActiveBlock::Thinking) {
                ev = fmt::format(
                    "event: content_block_start\n"
                    "data: {{\"type\":\"content_block_start\",\"index\":{},"
                    "\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
                    cur_block_idx);
            } else {
                ev = fmt::format(
                    "event: content_block_start\n"
                    "data: {{\"type\":\"content_block_start\",\"index\":{},"
                    "\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
                    cur_block_idx);
            }
            return writer.write_sse_chunk(ev);
        };

        backend->generate(gen, [&](const StreamChunk& ch) -> bool {
            if (gen.is_cancelled()) return false;
            if (ch.finish_reason == "error" || !ch.error_message.empty()) {
                backend_error = true;
                (void)close_active_block();
                const std::string emsg =
                    ch.error_message.empty() ? "Backend generation error" : ch.error_message;
                (void)writer.write_sse_chunk(
                    fmt::format("event: error\ndata: {}\n\n", make_anthropic_error(emsg, "api_error")));
                return false;
            }
            if (ch.completion_tokens > 0) output_tokens = ch.completion_tokens;
            else if (!ch.is_final && (ch.token_id >= 0 || !ch.text.empty() || !ch.reasoning_text.empty())) {
                ++output_tokens;
            }

            if (!ch.reasoning_text.empty()) {
                if (!ensure_block(ActiveBlock::Thinking)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
                std::string ev = fmt::format(
                    "event: content_block_delta\n"
                    "data: {{\"type\":\"content_block_delta\",\"index\":{},"
                    "\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}\n\n",
                    cur_block_idx, json_quote(ch.reasoning_text));
                if (!writer.write_sse_chunk(ev)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
            }

            if (!ch.text.empty()) {
                if (!ensure_block(ActiveBlock::Text)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
                std::string ev = fmt::format(
                    "event: content_block_delta\n"
                    "data: {{\"type\":\"content_block_delta\",\"index\":{},"
                    "\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                    cur_block_idx, json_quote(ch.text));
                if (!writer.write_sse_chunk(ev)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
            }

            if (ch.tool_call.has_value()) {
                saw_tool_call = true;
                if (!close_active_block()) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
                const uint32_t tidx = next_block_idx++;
                const ToolCall& tc = *ch.tool_call;
                const std::string tcid = tc.id.empty() ? fmt::format("toolu_{}", tidx + 1) : tc.id;
                std::string s_ev = fmt::format(
                    "event: content_block_start\n"
                    "data: {{\"type\":\"content_block_start\",\"index\":{},"
                    "\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}\n\n",
                    tidx, json_quote(tcid), json_quote(tc.name));
                std::string d_ev = fmt::format(
                    "event: content_block_delta\n"
                    "data: {{\"type\":\"content_block_delta\",\"index\":{},"
                    "\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\n",
                    tidx, json_quote(tc.arguments_json.empty() ? "{}" : tc.arguments_json));
                std::string e_ev = fmt::format(
                    "event: content_block_stop\n"
                    "data: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n",
                    tidx);
                if (!writer.write_sse_chunk(s_ev) || !writer.write_sse_chunk(d_ev) ||
                    !writer.write_sse_chunk(e_ev)) {
                    gen.cancel_flag->store(true, std::memory_order_relaxed);
                    return false;
                }
            }

            if (ch.is_final && !ch.finish_reason.empty()) {
                finish_reason = ch.finish_reason;
            }
            return true;
        });

        if (!backend_error && !gen.is_cancelled()) {
            (void)close_active_block();
            std::string stop_reason = map_anthropic_stop_reason(
                (saw_tool_call && finish_reason == "stop") ? std::string_view("tool_use")
                                                           : std::string_view(finish_reason));
            std::string md_ev = fmt::format(
                "event: message_delta\n"
                "data: {{\"type\":\"message_delta\","
                "\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},"
                "\"usage\":{{\"output_tokens\":{}}}}}\n\n",
                json_quote(stop_reason), output_tokens);
            (void)writer.write_sse_chunk(md_ev);
            (void)writer.write_sse_chunk("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        }
        writer.finish_sse();
    }
};

// -----------------------------------------------------------------------------
// HttpRouter Public Methods
// -----------------------------------------------------------------------------
HttpRouter::HttpRouter(
    std::shared_ptr<InferenceBackend> backend,
    std::shared_ptr<const Tokenizer> tokenizer,
    std::shared_ptr<const VocabGrammarIndex> grammar_index)
    : impl_(std::make_unique<Impl>())
{
    impl_->backend = std::move(backend);
    impl_->tokenizer = std::move(tokenizer);
    if (grammar_index) {
        impl_->grammar_index = std::move(grammar_index);
    } else if (impl_->tokenizer) {
        auto built = VocabGrammarIndex::build(*impl_->tokenizer);
        if (built) impl_->grammar_index = std::move(*built);
    }
}

HttpRouter::~HttpRouter() = default;

std::string_view HttpRouter::thermal_state_name(ThermalState state) noexcept {
    switch (state) {
        case ThermalState::Nominal:  return "nominal";
        case ThermalState::Fair:     return "fair";
        case ThermalState::Serious:  return "serious";
        case ThermalState::Critical: return "critical";
    }
    return "unknown";
}

std::string_view HttpRouter::precision_profile_name(PrecisionProfile profile) noexcept {
    switch (profile) {
        case PrecisionProfile::Exact:     return "exact";
        case PrecisionProfile::TurboSafe: return "turbo-safe";
    }
    return "unknown";
}

void HttpRouter::handle(const HttpRequest& req, HttpStreamWriter& writer) const {
    if (!impl_ || !impl_->backend || !impl_->tokenizer) {
        writer.send_response(500, "application/json",
                             make_openai_error("Server not initialized", "server_error"));
        return;
    }

    if (req.method == "OPTIONS") {
        writer.send_response(204, "text/plain", "");
        return;
    }

    // Strip query string for path matching
    std::string_view path = req.target;
    if (size_t qpos = path.find('?'); qpos != std::string_view::npos) {
        path = path.substr(0, qpos);
    }

    if (path == "/health") {
        if (req.method != "GET") {
            writer.send_response(405, "application/json", make_openai_error("Method Not Allowed"));
            return;
        }
        impl_->handle_health(writer);
        return;
    }
    if (path == "/metrics") {
        if (req.method != "GET") {
            writer.send_response(405, "application/json", make_openai_error("Method Not Allowed"));
            return;
        }
        impl_->handle_metrics(req, writer);
        return;
    }
    if (path == "/v1/models") {
        if (req.method != "GET") {
            writer.send_response(405, "application/json", make_openai_error("Method Not Allowed"));
            return;
        }
        impl_->handle_models(writer);
        return;
    }
    if (path == "/v1/chat/completions") {
        if (req.method != "POST") {
            writer.send_response(405, "application/json", make_openai_error("Method Not Allowed"));
            return;
        }
        impl_->handle_openai_chat(req, writer);
        return;
    }
    if (path == "/v1/completions") {
        if (req.method != "POST") {
            writer.send_response(405, "application/json", make_openai_error("Method Not Allowed"));
            return;
        }
        impl_->handle_openai_completions(req, writer);
        return;
    }
    if (path == "/v1/messages") {
        if (req.method != "POST") {
            writer.send_response(405, "application/json", make_anthropic_error("Method Not Allowed"));
            return;
        }
        impl_->handle_anthropic_messages(req, writer);
        return;
    }

    writer.send_response(404, "application/json",
                         make_openai_error(fmt::format("Unknown endpoint: {}", path), "not_found_error"));
}

// -----------------------------------------------------------------------------
// Boost.Beast / Boost.Asio Event-Driven TCP Server (Zero Spin Loops)
// -----------------------------------------------------------------------------
namespace {

class SocketStreamWriter final : public HttpStreamWriter {
public:
    explicit SocketStreamWriter(tcp::socket& sock) : sock_(sock) {}

    void send_response(
        uint32_t status_code,
        std::string_view content_type,
        std::string_view body) override
    {
        std::string raw = fmt::format(
            "HTTP/1.1 {} {}\r\n"
            "Content-Type: {}\r\n"
            "Content-Length: {}\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
            "Connection: close\r\n"
            "\r\n",
            status_code, http_reason_phrase(status_code), content_type, body.size());
        raw.append(body);
        beast::error_code ec;
        asio::write(sock_, asio::buffer(raw), ec);
    }

    bool begin_sse(uint32_t status_code) override {
        std::string hdr = fmt::format(
            "HTTP/1.1 {} {}\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n"
            "\r\n",
            status_code, http_reason_phrase(status_code));
        beast::error_code ec;
        asio::write(sock_, asio::buffer(hdr), ec);
        sse_open_ = !ec;
        return sse_open_;
    }

    bool write_sse_chunk(std::string_view data) override {
        if (!sse_open_ || data.empty()) return sse_open_;
        std::string frame = fmt::format("{:x}\r\n", data.size());
        frame.append(data);
        frame.append("\r\n");
        beast::error_code ec;
        asio::write(sock_, asio::buffer(frame), ec);
        if (ec) {
            sse_open_ = false;
            return false;
        }
        return true;
    }

    void finish_sse() override {
        if (!sse_open_) return;
        beast::error_code ec;
        asio::write(sock_, asio::buffer("0\r\n\r\n", 5), ec);
        sse_open_ = false;
    }

    void bind_cancel_flag(std::shared_ptr<std::atomic<bool>> flag) override {
        if (on_bind_cancel_) on_bind_cancel_(std::move(flag));
    }

    void set_cancel_binder(std::function<void(std::shared_ptr<std::atomic<bool>>)> cb) {
        on_bind_cancel_ = std::move(cb);
    }

private:
    tcp::socket& sock_;
    bool sse_open_ = false;
    std::function<void(std::shared_ptr<std::atomic<bool>>)> on_bind_cancel_;
};

} // namespace

struct HttpServer::Impl {
    ServerConfig config;
    std::shared_ptr<HttpRouter> router;

    asio::io_context ioc;
    asio::strand<asio::io_context::executor_type> accept_strand;
    std::unique_ptr<tcp::acceptor> acceptor;
    std::unique_ptr<asio::thread_pool> workers;
    std::vector<std::thread> io_threads;
    std::atomic<bool> running{false};
    std::atomic<uint16_t> actual_port{0};

    // Active connection & stream-cancellation tracking for race-free, non-hanging stop()
    std::mutex active_mu;
    std::unordered_set<std::shared_ptr<tcp::socket>> active_sockets;
    std::unordered_set<std::shared_ptr<std::atomic<bool>>> active_cancels;

    Impl(ServerConfig cfg, std::shared_ptr<HttpRouter> r)
        : config(std::move(cfg)),
          router(std::move(r)),
          ioc(static_cast<int>(std::max(1u, config.io_threads))),
          accept_strand(asio::make_strand(ioc)) {}

    void serve_connection(std::shared_ptr<tcp::socket> sock) {
        std::shared_ptr<std::atomic<bool>> bound_cancel;
        {
            std::lock_guard<std::mutex> lk(active_mu);
            if (!running.load(std::memory_order_relaxed)) {
                beast::error_code ec;
                sock->close(ec);
                return;
            }
            active_sockets.insert(sock);
        }

        // RAII cleanup ensuring socket & cancel flag are always unregistered
        struct ActiveGuard {
            Impl* self;
            std::shared_ptr<tcp::socket> sock;
            std::shared_ptr<std::atomic<bool>>* cancel_ptr;
            ~ActiveGuard() {
                std::lock_guard<std::mutex> lk(self->active_mu);
                self->active_sockets.erase(sock);
                if (cancel_ptr && *cancel_ptr) {
                    self->active_cancels.erase(*cancel_ptr);
                }
            }
        } guard{this, sock, &bound_cancel};

        beast::flat_buffer buffer;
        http::request_parser<http::string_body> parser;
        parser.body_limit(config.max_body_bytes);

        beast::error_code ec;
        http::read(*sock, buffer, parser, ec);
        if (ec) {
            if (ec == http::error::body_limit) {
                SocketStreamWriter w(*sock);
                w.send_response(413, "application/json",
                                make_openai_error("Request body exceeds server limit"));
            }
            beast::error_code shut_ec;
            sock->shutdown(tcp::socket::shutdown_both, shut_ec);
            return;
        }

        const auto& beast_req = parser.get();
        HttpRequest hreq;
        hreq.method = std::string(beast_req.method_string());
        hreq.target = std::string(beast_req.target());
        hreq.body = beast_req.body();
        for (const auto& field : beast_req) {
            hreq.headers[to_lower_ascii(field.name_string())] = std::string(field.value());
        }

        SocketStreamWriter writer(*sock);
        writer.set_cancel_binder([this, &bound_cancel](std::shared_ptr<std::atomic<bool>> flag) {
            std::lock_guard<std::mutex> lk(active_mu);
            bound_cancel = std::move(flag);
            if (bound_cancel) {
                if (!running.load(std::memory_order_relaxed)) {
                    bound_cancel->store(true, std::memory_order_relaxed);
                } else {
                    active_cancels.insert(bound_cancel);
                }
            }
        });

        router->handle(hreq, writer);

        beast::error_code shut_ec;
        sock->shutdown(tcp::socket::shutdown_send, shut_ec);
    }
};

HttpServer::HttpServer(ServerConfig config, std::shared_ptr<HttpRouter> router)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(router))) {}

HttpServer::~HttpServer() {
    stop();
}

Status HttpServer::start() {
    if (!impl_ || !impl_->router) {
        return make_error(ErrorCode::InvalidArgument, "HttpServer router is null");
    }
    if (impl_->running.load()) {
        return {};
    }

    beast::error_code ec;
    auto addr = asio::ip::make_address(impl_->config.host, ec);
    if (ec) {
        return make_error(ErrorCode::InvalidArgument,
                          fmt::format("Invalid bind host '{}': {}", impl_->config.host, ec.message()));
    }

    tcp::endpoint ep(addr, impl_->config.port);
    impl_->acceptor = std::make_unique<tcp::acceptor>(impl_->accept_strand);
    impl_->acceptor->open(ep.protocol(), ec);
    if (ec) {
        return make_error(ErrorCode::IoError, fmt::format("socket open failed: {}", ec.message()));
    }
    impl_->acceptor->set_option(asio::socket_base::reuse_address(true), ec);
    impl_->acceptor->bind(ep, ec);
    if (ec) {
        impl_->acceptor->close();
        return make_error(ErrorCode::IoError,
                          fmt::format("bind({}:{}) failed: {}", impl_->config.host, impl_->config.port, ec.message()));
    }
    impl_->acceptor->listen(asio::socket_base::max_listen_connections, ec);
    if (ec) {
        impl_->acceptor->close();
        return make_error(ErrorCode::IoError, fmt::format("listen failed: {}", ec.message()));
    }

    const auto local_ep = impl_->acceptor->local_endpoint(ec);
    impl_->actual_port.store(local_ep.port(), std::memory_order_relaxed);
    impl_->workers = std::make_unique<asio::thread_pool>(std::max(1u, impl_->config.worker_threads));
    impl_->running.store(true, std::memory_order_relaxed);

    // All acceptor operations are serialized on accept_strand (100% data-race-free with stop()).
    auto start_accept_loop = [raw = impl_.get()](auto&& self) -> void {
        if (!raw->running.load(std::memory_order_relaxed) || !raw->acceptor || !raw->acceptor->is_open()) {
            return;
        }
        auto sock = std::make_shared<tcp::socket>(raw->ioc);
        raw->acceptor->async_accept(
            *sock,
            asio::bind_executor(raw->accept_strand, [raw, sock, self](beast::error_code aec) {
                if (!aec && raw->running.load(std::memory_order_relaxed)) {
                    beast::error_code opt_ec;
                    sock->set_option(tcp::no_delay(true), opt_ec);
                    asio::post(*raw->workers, [raw, sock]() {
                        raw->serve_connection(sock);
                    });
                }
                if (raw->running.load(std::memory_order_relaxed) && raw->acceptor && raw->acceptor->is_open()) {
                    self(self);
                }
            }));
    };
    asio::post(impl_->accept_strand, [start_accept_loop]() mutable {
        start_accept_loop(start_accept_loop);
    });

    const uint32_t n_io = std::max(1u, impl_->config.io_threads);
    impl_->io_threads.reserve(n_io);
    for (uint32_t i = 0; i < n_io; ++i) {
        impl_->io_threads.emplace_back([raw = impl_.get()]() {
            raw->ioc.run();
        });
    }
    return {};
}

void HttpServer::stop() {
    if (!impl_ || !impl_->running.exchange(false)) return;

    // 1. Cancel & close acceptor strictly on accept_strand (zero data race with async_accept!)
    asio::post(impl_->accept_strand, [raw = impl_.get()]() {
        beast::error_code ec;
        if (raw->acceptor && raw->acceptor->is_open()) {
            raw->acceptor->cancel(ec);
            raw->acceptor->close(ec);
        }
    });

    // 2. Immediately cancel all active streams and close open client sockets so workers->join() never hangs!
    {
        std::lock_guard<std::mutex> lk(impl_->active_mu);
        for (const auto& flag : impl_->active_cancels) {
            if (flag) flag->store(true, std::memory_order_relaxed);
        }
        for (const auto& sock : impl_->active_sockets) {
            if (sock && sock->is_open()) {
                beast::error_code ec;
                sock->cancel(ec);
                sock->shutdown(tcp::socket::shutdown_both, ec);
                sock->close(ec);
            }
        }
    }

    // 3. Wait for io_context to drain cleanly after acceptor close, then join workers
    for (auto& t : impl_->io_threads) {
        if (t.joinable()) t.join();
    }
    impl_->io_threads.clear();
    if (impl_->workers) {
        impl_->workers->join();
        impl_->workers.reset();
    }
    impl_->ioc.restart();
}

uint16_t HttpServer::bound_port() const noexcept {
    return impl_ ? impl_->actual_port.load(std::memory_order_relaxed) : 0;
}

bool HttpServer::is_running() const noexcept {
    return impl_ && impl_->running.load(std::memory_order_relaxed);
}

} // namespace octoling
