#include "octoling/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <string_view>

namespace octoling {

namespace {

class IncrementalUtf8Buffer {
public:
    std::string push(std::string_view raw) {
        pending_.append(raw);
        size_t valid_end = 0;
        const size_t n = pending_.size();
        size_t i = 0;
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(pending_[i]);
            size_t seq_len = 1;
            if ((c & 0x80u) == 0) {
                seq_len = 1;
            } else if ((c & 0xE0u) == 0xC0u) {
                seq_len = 2;
            } else if ((c & 0xF0u) == 0xE0u) {
                seq_len = 3;
            } else if ((c & 0xF8u) == 0xF0u) {
                seq_len = 4;
            } else {
                ++i;
                valid_end = i;
                continue;
            }
            if (i + seq_len > n) {
                break;
            }
            i += seq_len;
            valid_end = i;
        }

        std::string out = pending_.substr(0, valid_end);
        pending_.erase(0, valid_end);
        return out;
    }

    std::string flush() {
        std::string out = std::move(pending_);
        pending_.clear();
        return out;
    }

private:
    std::string pending_;
};

enum class OutputChannel : uint8_t {
    Content = 0,
    Reasoning = 1,
    ToolJson = 2,
};

// Extract JSON string value for a given key (e.g. "name") respecting backslash escapes.
std::string extract_json_string_field(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const size_t kpos = json.find(needle);
    if (kpos == std::string_view::npos) return {};
    size_t i = json.find(':', kpos + needle.size());
    if (i == std::string_view::npos) return {};
    ++i;
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\n' || json[i] == '\r')) {
        ++i;
    }
    if (i >= json.size() || json[i] != '"') return {};
    ++i;
    std::string out;
    bool escaped = false;
    for (; i < json.size(); ++i) {
        const char ch = json[i];
        if (escaped) {
            out.push_back(ch);
            escaped = false;
        } else if (ch == '\\') {
            escaped = true;
        } else if (ch == '"') {
            return out;
        } else {
            out.push_back(ch);
        }
    }
    return {};
}

// Extract nested JSON object/value for key (e.g. "args" in {"name":"fn","args":{...}}).
std::string extract_json_value_field(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const size_t kpos = json.find(needle);
    if (kpos == std::string_view::npos) return {};
    size_t i = json.find(':', kpos + needle.size());
    if (i == std::string_view::npos) return {};
    ++i;
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\n' || json[i] == '\r')) {
        ++i;
    }
    if (i >= json.size()) return {};

    if (json[i] == '{' || json[i] == '[') {
        const char open_ch = json[i];
        const char close_ch = (open_ch == '{') ? '}' : ']';
        const size_t start = i;
        int depth = 0;
        bool in_str = false;
        bool escaped = false;
        for (; i < json.size(); ++i) {
            const char c = json[i];
            if (in_str) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
            } else if (c == open_ch) {
                ++depth;
            } else if (c == close_ch) {
                --depth;
                if (depth == 0) {
                    return std::string(json.substr(start, i - start + 1));
                }
            }
        }
    }
    return {};
}

// Computes the longest suffix of `buf` that is a proper prefix of any stop sequence.
size_t longest_stop_prefix_holdback(
    std::string_view buf,
    const std::vector<std::string>& stop_sequences) noexcept
{
    size_t best_hold = 0;
    for (const auto& stop : stop_sequences) {
        if (stop.size() <= 1) continue;
        const size_t max_k = std::min(buf.size(), stop.size() - 1);
        for (size_t k = max_k; k > best_hold; --k) {
            if (buf.substr(buf.size() - k) == std::string_view(stop).substr(0, k)) {
                best_hold = k;
                break;
            }
        }
    }
    return best_hold;
}

} // namespace

SchedulerBackend::SchedulerBackend(
    std::shared_ptr<Scheduler> scheduler,
    std::shared_ptr<const Tokenizer> tokenizer,
    TokenDecodeFn fallback_token_decoder)
    : scheduler_(std::move(scheduler)),
      tokenizer_(std::move(tokenizer)),
      fallback_token_decoder_(std::move(fallback_token_decoder)),
      started_at_(std::chrono::steady_clock::now())
{}

std::vector<ModelInfo> SchedulerBackend::list_models() const {
    ModelInfo info;
    if (scheduler_) {
        info.id = scheduler_->engine().model_id();
    }
    info.owned_by = "thinkingmachines";
    info.max_context_length = ModelConfig::max_seq_len;
    info.supports_vision = true;
    info.supports_tools = true;
    info.supports_varloop = true;
    return {info};
}

HealthStatus SchedulerBackend::get_health() const {
    HealthStatus h;
    h.healthy = (scheduler_ != nullptr);
    h.status = h.healthy ? "ok" : "degraded";
    if (scheduler_) {
        const SchedulerStats s = scheduler_->stats();
        h.model_id = scheduler_->engine().model_id();
        h.precision_profile = scheduler_->engine().precision_profile();
        h.thermal_state = s.thermal.current_state;
        h.active_streams = s.active_streams;
    }
    h.uptime_seconds = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - started_at_).count());
    return h;
}

MetricsSnapshot SchedulerBackend::get_metrics() const {
    MetricsSnapshot m;
    if (!scheduler_) {
        return m;
    }
    const SchedulerStats s = scheduler_->stats();
    m.decode_tok_per_sec = s.decode_tok_per_sec;
    m.prefill_tok_per_sec = s.prefill_tok_per_sec;
    m.avg_ttft_ms = s.avg_ttft_ms;
    m.p99_ttft_ms = s.p99_ttft_ms;
    m.active_streams = s.active_streams;
    m.total_requests = s.total_requests_submitted;
    m.total_prompt_tokens = s.total_prompt_tokens;
    m.total_completion_tokens = s.total_completion_tokens;
    m.thermal_state = s.thermal.current_state;

    m.radix_cache_hit_tokens = s.radix_hit_tokens;
    m.radix_cache_miss_tokens = s.radix_miss_tokens;
    m.radix_cache_used_bytes = s.radix.used_bytes;
    m.radix_cache_capacity_bytes = s.radix.capacity_bytes;

    m.dspark_acceptance_rate = s.dspark_acceptance_rate;
    m.grammar_bypass_count = s.grammar_bypass_count;
    return m;
}

std::string SchedulerBackend::decode_single_token(TokenId id) const {
    if (id < 0 || static_cast<uint32_t>(id) >= ModelConfig::real_vocab_end) {
        return {};
    }
#if defined(OCTOLING_HAS_FRONTEND)
    if (tokenizer_) {
        return std::string(tokenizer_->token_bytes(id));
    }
#endif
    if (fallback_token_decoder_) {
        return fallback_token_decoder_(id);
    }
    return {};
}

void SchedulerBackend::generate(
    const GenerationRequest& req,
    const std::function<bool(const StreamChunk&)>& on_chunk)
{
    if (!scheduler_) {
        StreamChunk err;
        err.is_final = true;
        err.finish_reason = "error";
        err.error_message = "scheduler backend is not initialized";
        if (on_chunk) on_chunk(err);
        return;
    }

    auto local_cancel = req.cancel_flag
        ? req.cancel_flag
        : std::make_shared<std::atomic<bool>>(false);

    std::mutex done_mu;
    std::condition_variable done_cv;
    bool finished = false;

    IncrementalUtf8Buffer utf8_buf;
    OutputChannel channel = OutputChannel::Content;
    std::string stop_holdback;
    std::string pending_tool_json;
    uint32_t tool_call_counter = 0;
    bool emitted_tool_call = false;
    bool stopped_by_sequence = false;

    SchedulerRequest sreq;
    sreq.request_id = req.request_id;
    sreq.prompt_tokens = req.prompt_tokens;
    sreq.images = req.images;
    sreq.max_tokens = req.max_tokens;
    sreq.temperature = req.temperature;
    sreq.top_p = req.top_p;
    sreq.top_k = req.top_k;
    sreq.seed = req.seed;
    sreq.stop_token_ids = req.stop_token_ids;
    // Preserve daemon/turn-boundary varloop passes (--varloop-passes N / set_turn_varloop_passes)
    // unless the caller explicitly specified a non-default per-request override.
    if (req.varloop_passes != ModelConfig::default_loop_passes) {
        sreq.varloop_passes = VarloopPolicy::clamp_passes(req.varloop_passes);
    } else if (!scheduler_->config().varloop.research_profile_enabled &&
               scheduler_->turn_varloop_passes() == ModelConfig::default_loop_passes) {
        sreq.varloop_passes = ModelConfig::default_loop_passes;
    } else {
        sreq.varloop_passes = std::nullopt;
    }
    sreq.compiled_grammar = req.compiled_grammar;
    sreq.cancel_flag = local_cancel;

    sreq.on_token = [&](const ScheduledTokenEvent& ev) -> bool {
        if (ev.is_final) {
            std::string tail = utf8_buf.flush();
            if (!stopped_by_sequence) {
                if (channel == OutputChannel::Content) {
                    stop_holdback.append(tail);
                    if (!stop_holdback.empty() && on_chunk) {
                        StreamChunk flush_chunk;
                        flush_chunk.text = std::move(stop_holdback);
                        stop_holdback.clear();
                        (void)on_chunk(flush_chunk);
                    }
                } else if (channel == OutputChannel::Reasoning && !tail.empty() && on_chunk) {
                    StreamChunk flush_chunk;
                    flush_chunk.reasoning_text = std::move(tail);
                    (void)on_chunk(flush_chunk);
                }
            }

            if (on_chunk) {
                StreamChunk final_chunk;
                final_chunk.is_final = true;
                if (stopped_by_sequence) {
                    final_chunk.finish_reason = "stop";
                } else if (emitted_tool_call && ev.finish_reason == "stop") {
                    final_chunk.finish_reason = "tool_calls";
                } else {
                    final_chunk.finish_reason = ev.finish_reason;
                }
                final_chunk.error_message = ev.error_message;
                final_chunk.prompt_tokens = ev.prompt_tokens;
                final_chunk.completion_tokens = ev.completion_tokens;
                final_chunk.ttft_ms = ev.ttft_ms;
                final_chunk.decode_tok_per_sec = ev.decode_tok_per_sec;
                (void)on_chunk(final_chunk);
            }

            {
                std::lock_guard<std::mutex> lock(done_mu);
                finished = true;
            }
            done_cv.notify_all();
            return true;
        }

        // Structural Inkling 2 Mini channel tokens
        if (ev.token_id == special_tokens::kContentThinking) {
            channel = OutputChannel::Reasoning;
            return true;
        }
        if (ev.token_id == special_tokens::kContentText ||
            ev.token_id == special_tokens::kContentToolError ||
            ev.token_id == special_tokens::kContentInvokeToolText) {
            channel = OutputChannel::Content;
            return true;
        }
        if (ev.token_id == special_tokens::kContentInvokeToolJson) {
            channel = OutputChannel::ToolJson;
            pending_tool_json.clear();
            return true;
        }
        if (ev.token_id == special_tokens::kEndMessage) {
            if (channel == OutputChannel::ToolJson && !pending_tool_json.empty()) {
                StreamChunk tc_chunk;
                tc_chunk.token_id = ev.token_id;
                ToolCall tc;
                tc.id = "call_" + std::to_string(++tool_call_counter);
                tc.name = extract_json_string_field(pending_tool_json, "name");
                std::string args_json = extract_json_value_field(pending_tool_json, "args");
                if (args_json.empty()) {
                    args_json = extract_json_value_field(pending_tool_json, "arguments");
                }
                tc.arguments_json = args_json.empty() ? "{}" : std::move(args_json);
                tc_chunk.tool_call = std::move(tc);
                pending_tool_json.clear();
                emitted_tool_call = true;
                channel = OutputChannel::Content;
                if (on_chunk && !on_chunk(tc_chunk)) {
                    local_cancel->store(true, std::memory_order_relaxed);
                    return false;
                }
            } else {
                channel = OutputChannel::Content;
            }
            return true;
        }
        if (Tokenizer::is_special_token(ev.token_id)) {
            return true;
        }

        const std::string raw = decode_single_token(ev.token_id);
        std::string delta = utf8_buf.push(raw);

        if (channel == OutputChannel::ToolJson) {
            pending_tool_json.append(delta);
            return true;
        }

        if (channel == OutputChannel::Reasoning) {
            if (on_chunk && (!delta.empty() || raw.empty())) {
                StreamChunk chunk;
                chunk.token_id = ev.token_id;
                chunk.reasoning_text = std::move(delta);
                chunk.prompt_tokens = ev.prompt_tokens;
                chunk.completion_tokens = ev.completion_tokens;
                chunk.ttft_ms = ev.ttft_ms;
                if (!on_chunk(chunk)) {
                    local_cancel->store(true, std::memory_order_relaxed);
                    return false;
                }
            }
            return true;
        }

        // Content channel with leak-free streaming stop-sequence holdback buffer
        if (!req.stop_sequences.empty()) {
            stop_holdback.append(delta);

            // Search for earliest complete stop sequence anywhere inside stop_holdback
            size_t earliest_pos = std::string::npos;
            for (const auto& stop : req.stop_sequences) {
                if (stop.empty()) continue;
                const size_t pos = stop_holdback.find(stop);
                if (pos != std::string::npos && pos < earliest_pos) {
                    earliest_pos = pos;
                }
            }

            if (earliest_pos != std::string::npos) {
                stopped_by_sequence = true;
                if (earliest_pos > 0 && on_chunk) {
                    StreamChunk chunk;
                    chunk.token_id = ev.token_id;
                    chunk.text = stop_holdback.substr(0, earliest_pos);
                    chunk.prompt_tokens = ev.prompt_tokens;
                    chunk.completion_tokens = ev.completion_tokens;
                    chunk.ttft_ms = ev.ttft_ms;
                    (void)on_chunk(chunk);
                }
                stop_holdback.clear();
                local_cancel->store(true, std::memory_order_relaxed);
                return false;
            }

            const size_t hold_len = longest_stop_prefix_holdback(stop_holdback, req.stop_sequences);
            const size_t emit_len = stop_holdback.size() - hold_len;
            if (emit_len > 0 && on_chunk) {
                StreamChunk chunk;
                chunk.token_id = ev.token_id;
                chunk.text = stop_holdback.substr(0, emit_len);
                chunk.prompt_tokens = ev.prompt_tokens;
                chunk.completion_tokens = ev.completion_tokens;
                chunk.ttft_ms = ev.ttft_ms;
                stop_holdback.erase(0, emit_len);
                if (!on_chunk(chunk)) {
                    local_cancel->store(true, std::memory_order_relaxed);
                    return false;
                }
            }
            return true;
        }

        if (on_chunk && (!delta.empty() || raw.empty())) {
            StreamChunk chunk;
            chunk.token_id = ev.token_id;
            chunk.text = std::move(delta);
            chunk.prompt_tokens = ev.prompt_tokens;
            chunk.completion_tokens = ev.completion_tokens;
            chunk.ttft_ms = ev.ttft_ms;
            if (!on_chunk(chunk)) {
                local_cancel->store(true, std::memory_order_relaxed);
                return false;
            }
        }
        return true;
    };

    (void)scheduler_->submit(std::move(sreq));

    std::unique_lock<std::mutex> lock(done_mu);
    done_cv.wait(lock, [&]() { return finished; });
}

} // namespace octoling
