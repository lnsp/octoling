#include "octoling/tokenizer.hpp"

#include <fmt/format.h>

#include <bit>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_set>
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

} // namespace

int main() {
    using namespace octoling;

    const std::filesystem::path model_dir = OCTOLING_MODEL_DIR;
    std::cout << "[test_tokenizer] Loading tokenizer from " << model_dir << "\n";

    const auto t0 = std::chrono::steady_clock::now();
    auto tok_res = Tokenizer::load(model_dir);
    if (!tok_res) {
        std::cerr << "[FATAL] Tokenizer::load failed: " << tok_res.error().message << "\n";
        return 1;
    }
    const Tokenizer& tok = *tok_res;
    const auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << fmt::format("[test_tokenizer] Loaded 200,058 tokens in {:.1f} ms\n", load_ms);

    // 1. Exact vocab layout invariants (Ground Truth D1)
    CHECK_EQ(tok.bpe_vocab_size(), 199998u);
    CHECK_EQ(tok.vocab_size(), 200058u);
    CHECK_EQ(tok.eos_token_id(), 200006);
    CHECK_EQ(tok.pad_token_id(), 199999);
    CHECK_EQ(tok.end_message_token_id(), 200010);
    CHECK_EQ(tok.image_token_id(), 200054);
    CHECK_EQ(tok.model_max_length(), 1048576u);

    CHECK_EQ(tok.token_bytes(199998), "<|unused|>");
    CHECK_EQ(tok.token_bytes(199999), "<|endoftext|>");
    CHECK_EQ(tok.token_bytes(200006), "<|content_model_end_sampling|>");
    CHECK_EQ(tok.token_bytes(200010), "<|end_message|>");
    CHECK_EQ(tok.token_bytes(200049), "<|content_invoke_tool_json|>");
    CHECK_EQ(tok.token_bytes(200054), "<|unused_200054|>");
    CHECK_EQ(tok.token_bytes(200057), "<|content_invoke_tool_text|>");

    // Padding IDs [200,058 .. 201,087] MUST NEVER be valid or decoded
    CHECK(!Tokenizer::is_valid_token(200058));
    CHECK(!Tokenizer::is_valid_token(201023));
    CHECK(!Tokenizer::is_valid_token(201087));
    CHECK(!Tokenizer::is_valid_token(-1));
    CHECK(tok.token_bytes(200058).empty());
    CHECK(tok.token_bytes(201023).empty());
    std::vector<TokenId> pad_ids = {200058, 200500, 201023, 201087};
    CHECK(tok.decode(pad_ids).empty());

    // 2. Full byte-for-byte cross-check against HuggingFace model/tokenizer.json
    const auto tv0 = std::chrono::steady_clock::now();
    auto verify_status = tok.verify_against_tokenizer_json(model_dir / "tokenizer.json");
    if (!verify_status) {
        std::cerr << "[FAIL] verify_against_tokenizer_json: " << verify_status.error().message << "\n";
        ++g_failures;
    } else {
        const auto tv1 = std::chrono::steady_clock::now();
        const double vms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        std::cout << fmt::format(
            "[test_tokenizer] Cross-checked all 199,998 BPE + 60 special tokens against tokenizer.json in {:.1f} ms (0 mismatches)\n",
            vms);
    }

    // 3. Exact BPE token ID verification against model/tokenizer.json reference vectors
    {
        auto check_ids = [&](std::string_view text, const std::vector<TokenId>& expected) {
            auto got = tok.encode(text, false);
            if (got != expected) {
                std::cerr << "[FAIL] Token ID mismatch for '" << text << "'\n  got:      ";
                for (TokenId id : got) std::cerr << id << " ";
                std::cerr << "\n  expected: ";
                for (TokenId id : expected) std::cerr << id << " ";
                std::cerr << "\n";
                ++g_failures;
            }
        };
        check_ids("supercalifragilisticexpialidocious",
                  {2165, 1426, 336, 4532, 291, 71003, 4841, 888, 313, 38305, 992});
        check_ids("Inkling2LoopForConditionalGeneration",
                  {368, 38297, 17, 33925, 1030, 38664, 266, 101062});
        check_ids("w13_weight_outer_scale_denominator",
                  {86, 68079, 62, 4605, 62, 65600, 62, 2275, 62, 107791});
        check_ids("   \n\t   ", {149867, 197, 149862});
    }

    // 4. Round-trip tests: English, contractions, code, Unicode/emoji, JSON, long pieces, special tokens
    const std::vector<std::string> roundtrip_samples = {
        "Hello, world! Don't you think we've built something fast? IT'S 2026 and I'll verify you'd agree.",
        "template <typename T>\nconstexpr auto fast_dot(std::span<const T> a, std::span<const T> b) {\n    return std::inner_product(a.begin(), a.end(), b.begin(), T{0});\n}\n",
        "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "こんにちは世界！机器学习与推理引擎 🚀🔥✨👨‍👩‍👧‍👦 مرحبا بالعالم café résumé naïve",
        R"({"model":"inkling-2-mini","varloop":3,"scores":[0.99,-1.25e-4,true,false,null],"nested":{"escaped":"a\"b\\c\n\t"}})",
        std::string(300, 'x') + "abc1234567890" + std::string(200, '_'), // >128 B piece exercising heap BPE path
        "   \r\n\r\n  leading and trailing spaces   \t  ",
        "",
    };

    for (const std::string& sample : roundtrip_samples) {
        auto ids = tok.encode(sample, true);
        for (TokenId id : ids) {
            CHECK(Tokenizer::is_valid_token(id));
            CHECK(id < static_cast<TokenId>(ModelConfig::real_vocab_end));
        }
        std::string decoded = tok.decode(ids, false);
        CHECK_EQ(decoded, sample);
    }

    // Special token recognition vs allow_special_tokens=false
    {
        std::string with_special =
            "<|message_system|><|content_text|>Hi<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|><|content_model_end_sampling|>";
        auto ids = tok.encode(with_special, true);
        CHECK_EQ(tok.decode(ids, false), with_special);
        CHECK(ids.size() >= 8);
        CHECK_EQ(ids[0], special_tokens::kMessageSystem);
        CHECK_EQ(ids[1], special_tokens::kContentText);
        CHECK_EQ(ids.back(), special_tokens::kModelEndSampling);
        CHECK(std::find(ids.begin(), ids.end(), special_tokens::kImagePlaceholder) != ids.end());

        // Skipping special tokens leaves only "Hi"
        CHECK_EQ(tok.decode(ids, true), "Hi");

        // Disabling special token parsing encodes literally using BPE tokens < 199,998
        auto plain_ids = tok.encode(with_special, false);
        CHECK_EQ(tok.decode(plain_ids, false), with_special);
        for (TokenId id : plain_ids) {
            CHECK(Tokenizer::is_bpe_token(id));
        }
    }

    // All 60 special tokens round-trip individually
    for (uint32_t sid = ModelConfig::special_vocab_start; sid < ModelConfig::real_vocab_end; ++sid) {
        std::string_view sv = tok.token_bytes(static_cast<TokenId>(sid));
        auto ids = tok.encode(sv, true);
        CHECK_EQ(ids.size(), 1u);
        if (ids.size() == 1) {
            CHECK_EQ(ids[0], static_cast<TokenId>(sid));
        }
    }

    // 5. Incremental UTF-8 stream decoder test (split emoji/CJK + invalid byte -> U+FFFD)
    {
        Utf8StreamDecoder dec;
        const std::string emoji = "Hi 🚀世界!";
        std::string rebuilt;
        for (char c : emoji) {
            std::string chunk = dec.push(std::string_view(&c, 1));
            rebuilt.append(chunk);
        }
        rebuilt.append(dec.flush());
        CHECK_EQ(rebuilt, emoji);

        // Invalid UTF-8 bytes (stray continuation 0x80, broken 2-byte C3 20, overlong C0 AF) -> U+FFFD
        dec.reset();
        std::string bad_in;
        bad_in.push_back('A');
        bad_in.push_back(static_cast<char>(0x80)); // stray continuation
        bad_in.push_back(static_cast<char>(0xC3)); // broken 2-byte lead followed by ASCII 'B'
        bad_in.push_back('B');
        std::string out = dec.push(bad_in);
        out.append(dec.flush());
        CHECK_EQ(out, "A\xEF\xBF\xBD\xEF\xBF\xBD" "B");

        // Malformed UTF-8 bytes passed to encode() must not trigger UB and must round-trip losslessly
        std::string raw_bytes = "ok";
        raw_bytes.push_back(static_cast<char>(0xFF));
        raw_bytes.push_back(static_cast<char>(0x80));
        raw_bytes.append("🚀end");
        auto raw_ids = tok.encode(raw_bytes, true);
        CHECK_EQ(tok.decode(raw_ids, false), raw_bytes);

        // Linear-time bounded "<|" special scan test (20,000 unclosed "<|" sequences)
        std::string many_lt_pipe;
        many_lt_pipe.reserve(40000);
        for (int i = 0; i < 20000; ++i) many_lt_pipe.append("<|");
        const auto tl0 = std::chrono::steady_clock::now();
        auto lp_ids = tok.encode(many_lt_pipe, true);
        const auto tl1 = std::chrono::steady_clock::now();
        const double lp_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
        CHECK_EQ(tok.decode(lp_ids, false), many_lt_pipe);
        CHECK(lp_ms < 250.0); // O(N^2) would take seconds; O(N) takes a few ms
    }

    // 6. Chat template rendering + response parsing (matching model/chat_template.jinja)
    {
        ChatTemplateOptions opts;
        opts.reasoning_effort_name = "medium"; // 0.7
        opts.tools.push_back(ToolDefinition{
            .type = "function",
            .name = "get_weather",
            .description = "Fetch weather",
            .parameters_json = R"({"required":["city"],"type":"object","properties":{"city":{"type":"string"}}})",
        });

        std::vector<ChatMessage> msgs;
        msgs.push_back(ChatMessage{.role = "system", .content = "You are concise."});
        msgs.push_back(ChatMessage{
            .role = "user",
            .parts = {
                ContentPart{.type = ContentPart::Type::Text, .text = "Look at this:"},
                ContentPart{.type = ContentPart::Type::Image, .image_url = "https://example.com/img.png"},
            },
        });
        msgs.push_back(ChatMessage{
            .role = "assistant",
            .reasoning_content = "Checking weather tool.",
            .tool_calls = {ToolCall{
                .id = "call_1",
                .name = "get_weather",
                .arguments_json = R"({"unit":"c","city":"Oslo"})",
            }},
        });
        msgs.push_back(ChatMessage{
            .role = "tool",
            .tool_call_id = "call_1",
            .content = R"({"temp":12})",
        });

        auto rendered = tok.render_chat_template(msgs, opts);
        if (!rendered) {
            std::cerr << "[FAIL] render_chat_template: " << rendered.error().message << "\n";
            ++g_failures;
        } else {
            const std::string& r = *rendered;
            // Verify tool declaration emitted first with sorted keys
            CHECK(r.starts_with(
                R"(<|message_system|>tool_declare<|content_xml|>[{"description":"Fetch weather","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]<|end_message|>)"));
            // Verify system message before effort, then effort emitted right before first non-system message
            CHECK(r.find("<|message_system|><|content_text|>You are concise.<|end_message|>"
                         "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>") !=
                  std::string::npos);
            // Verify image placeholder token <|unused_200054|>
            CHECK(r.find("<|message_user|><|content_image|><|unused_200054|><|end_message|>") !=
                  std::string::npos);
            // Verify assistant reasoning + sorted tool call args + EOS
            CHECK(r.find("<|message_model|><|content_thinking|>Checking weather tool.<|end_message|>"
                         "<|message_model|>get_weather<|content_invoke_tool_json|>"
                         R"({"name":"get_weather","args":{"city":"Oslo","unit":"c"}}<|end_message|>)"
                         "<|content_model_end_sampling|>") != std::string::npos);
            // Verify tool message inherited function name "get_weather" from tool_call_id
            CHECK(r.find(R"(<|message_tool|>get_weather<|content_text|>{"temp":12}<|end_message|>)") !=
                  std::string::npos);

            // Round-trip encode/decode the full rendered chat template!
            auto chat_ids = tok.encode(r, true);
            CHECK_EQ(tok.decode(chat_ids, false), r);
        }

        // Verify effort="none" formats as "0"
        ChatTemplateOptions none_opts;
        none_opts.reasoning_effort_name = "none";
        std::vector<ChatMessage> simple = {ChatMessage{.role = "user", .content = "hi"}};
        auto none_res = tok.render_chat_template(simple, none_opts);
        CHECK(none_res.has_value());
        if (none_res) {
            CHECK(none_res->starts_with(
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"));
        }

        // Verify out-of-range reasoning effort rejected
        ChatTemplateOptions bad_opts;
        bad_opts.reasoning_effort_value = 1.5;
        CHECK(!tok.render_chat_template(simple, bad_opts).has_value());

        // Verify response parser
        const std::string raw_resp =
            "<|message_model|><|content_thinking|>Step 1<|end_message|>"
            "<|message_model|><|content_text|>Done!<|end_message|>"
            R"(<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"q":"octoling"}}<|end_message|>)"
            "<|content_model_end_sampling|>";
        auto parsed = Tokenizer::parse_assistant_response(raw_resp);
        CHECK_EQ(parsed.reasoning_content, "Step 1");
        CHECK_EQ(parsed.content, "Done!");
        CHECK_EQ(parsed.tool_calls.size(), 1u);
        if (parsed.tool_calls.size() == 1) {
            CHECK_EQ(parsed.tool_calls[0].name, "search");
            CHECK_EQ(parsed.tool_calls[0].arguments_json, R"({"q":"octoling"})");
        }
    }

    // 7. Top-32k remap table builder invariants (128 KB LUT + 60 pinned specials + zero padding)
    {
        Top32kTable t32 = tok.build_top32k_table();
        CHECK_EQ(Top32kTable::lut_bytes(), 131072u);
        CHECK_EQ(t32.compact_to_full.size(), 32768u);
        CHECK_EQ(t32.full_to_compact.size(), 200058u);
        CHECK_EQ(t32.bitmap.size(), 3142u);

        // Verify all 60 special tokens [199,998 .. 200,057] are pinned
        for (uint32_t sid = ModelConfig::special_vocab_start; sid < ModelConfig::real_vocab_end; ++sid) {
            CHECK(t32.contains(static_cast<TokenId>(sid)));
            CHECK(t32.to_compact(static_cast<TokenId>(sid)) >= 0);
        }

        // Verify JSON structural delimiters are pinned
        for (char c : std::string_view("{}[]:,\"\\-.0123456789 \t\n\r")) {
            auto enc = tok.encode(std::string_view(&c, 1), false);
            CHECK_EQ(enc.size(), 1u);
            CHECK(t32.contains(enc[0]));
        }

        // Verify exact bijection, uniqueness, and zero padding IDs >= 200,058
        std::unordered_set<uint32_t> unique_ids;
        unique_ids.reserve(32768);
        for (uint32_t c = 0; c < Top32kTable::kSize; ++c) {
            uint32_t fid = t32.compact_to_full[c];
            CHECK(fid < ModelConfig::real_vocab_end);
            CHECK_EQ(t32.full_to_compact[fid], static_cast<int32_t>(c));
            unique_ids.insert(fid);
        }
        CHECK_EQ(unique_ids.size(), 32768u);

        // Verify bitmap popcount == 32,768 and padding region [200,058 .. 201,087] == 0
        uint32_t total_bits = 0;
        for (uint64_t w : t32.bitmap) total_bits += static_cast<uint32_t>(std::popcount(w));
        CHECK_EQ(total_bits, 32768u);
        CHECK_EQ(t32.bitmap[200058 / 64] & ~((1ULL << (200058 % 64)) - 1ULL), 0ULL);
        for (size_t w = 200058 / 64 + 1; w < t32.bitmap.size(); ++w) {
            CHECK_EQ(t32.bitmap[w], 0ULL);
        }
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_tokenizer: all assertions passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_tokenizer: " << g_failures << " failure(s).\n";
    return 1;
}
