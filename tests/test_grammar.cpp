#include "octoling/grammar.hpp"
#include "octoling/tokenizer.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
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

void verify_padding_hard_zeroed(const octoling::GrammarMaskResult& mask) {
    CHECK_EQ(mask.bitmask.size(), octoling::kGrammarBitmaskWords);
    CHECK_EQ(mask.bitmask[octoling::kGrammarLastValidWord] & ~octoling::kGrammarLastValidMask, 0ULL);
    for (size_t w = octoling::kGrammarLastValidWord + 1; w < octoling::kGrammarBitmaskWords; ++w) {
        CHECK_EQ(mask.bitmask[w], 0ULL);
    }
}

// Reference softmax checking for zero NaNs and exact probability sum
bool softmax_is_finite_and_normalized(std::span<const float> logits, double& out_sum) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (std::isnan(v)) return false;
        if (v > max_v) max_v = v;
    }
    if (!std::isfinite(max_v)) return false; // All -inf would yield softmax(-inf) = NaN!

    double sum = 0.0;
    for (float v : logits) {
        double p = std::exp(static_cast<double>(v - max_v));
        if (std::isnan(p) || std::isinf(p)) return false;
        sum += p;
    }
    if (sum <= 0.0 || std::isnan(sum) || std::isinf(sum)) return false;
    out_sum = 0.0;
    for (float v : logits) {
        double p = std::exp(static_cast<double>(v - max_v)) / sum;
        if (std::isnan(p)) return false;
        out_sum += p;
    }
    return std::abs(out_sum - 1.0) < 1e-5;
}

} // namespace

int main() {
    using namespace octoling;

    const std::filesystem::path model_dir = OCTOLING_MODEL_DIR;
    auto tok_res = Tokenizer::load(model_dir);
    if (!tok_res) {
        std::cerr << "[FATAL] Tokenizer::load failed: " << tok_res.error().message << "\n";
        return 1;
    }
    const Tokenizer& tok = *tok_res;
    const Top32kTable top32k = tok.build_top32k_table();

    const auto ti0 = std::chrono::steady_clock::now();
    auto idx_res = VocabGrammarIndex::build(tok);
    if (!idx_res) {
        std::cerr << "[FATAL] VocabGrammarIndex::build failed: " << idx_res.error().message << "\n";
        return 1;
    }
    auto vocab_idx = *idx_res;
    const auto ti1 = std::chrono::steady_clock::now();
    std::cout << fmt::format("[test_grammar] Built VocabGrammarIndex (200,058 tokens) in {:.1f} ms\n",
                             std::chrono::duration<double, std::milli>(ti1 - ti0).count());

    // -------------------------------------------------------------------------
    // Test 1: Strict Generic JSON Enforcement
    // -------------------------------------------------------------------------
    {
        auto g_res = CompiledGrammar::from_json(vocab_idx);
        CHECK(g_res.has_value());
        GrammarMatcher matcher(*g_res);

        const std::string valid_json =
            R"({"name":"Inkling 2 🚀","count":42,"ratio":-3.14e+2,"ok":true,"empty":null,"arr":[1,"a\"b\\c\n\u0041",{"nested":false}]})";
        auto tokens = tok.encode(valid_json, false);
        for (TokenId tid : tokens) {
            auto mask = matcher.compute_mask(&top32k);
            verify_padding_hard_zeroed(mask);
            CHECK(mask.is_allowed(tid));
            CHECK(!mask.is_allowed(ModelConfig::eos_token_id)); // Incomplete JSON cannot EOS
            CHECK(matcher.accept_token(tid));
        }
        auto end_mask = matcher.compute_mask(&top32k);
        verify_padding_hard_zeroed(end_mask);
        CHECK(end_mask.is_allowed(ModelConfig::eos_token_id));
        CHECK(matcher.is_accepting());
        CHECK(matcher.accept_token(ModelConfig::eos_token_id));
        CHECK(matcher.is_terminated());

        // Reject invalid JSON constructs
        matcher.reset();
        CHECK(!matcher.accept_bytes("{unquoted:1}"));
        matcher.reset();
        CHECK(!matcher.accept_bytes(R"({"a":1,})")); // Trailing comma forbidden
        matcher.reset();
        CHECK(!matcher.accept_bytes(R"({"a":01})")); // Leading zero forbidden
        matcher.reset();
        CHECK(!matcher.accept_bytes("{\"a\":\"raw\nnewline\"}")); // Unescaped control char forbidden
        matcher.reset();
        CHECK(matcher.accept_bytes(R"({"a":1)"));
        CHECK(!matcher.is_accepting());
        CHECK(!matcher.accept_token(ModelConfig::eos_token_id));
    }

    // -------------------------------------------------------------------------
    // Test 2: Complex Nested JSON Schema (required, enum, pattern, $ref, types, additionalProperties:false)
    // -------------------------------------------------------------------------
    const std::string complex_schema = R"({
        "type": "object",
        "$defs": {
            "Tag": {
                "type": "object",
                "properties": {
                    "key": { "type": "string", "minLength": 1 },
                    "priority": { "type": "integer" }
                },
                "required": ["key", "priority"],
                "additionalProperties": false
            }
        },
        "properties": {
            "ticket_id": { "type": "string", "pattern": "^[A-Z]{2}-[0-9]{4}$" },
            "status": { "enum": ["open", "in_progress", "closed"] },
            "score": { "type": "number" },
            "note": { "type": ["string", "null"] },
            "verified": { "type": "boolean" },
            "tags": {
                "type": "array",
                "items": { "$ref": "#/$defs/Tag" },
                "minItems": 1,
                "maxItems": 3
            }
        },
        "required": ["ticket_id", "status", "tags"],
        "additionalProperties": false
    })";

    auto schema_g_res = CompiledGrammar::from_json_schema(vocab_idx, complex_schema);
    if (!schema_g_res) {
        std::cerr << "[FATAL] Schema compile failed: " << schema_g_res.error().message << "\n";
        return 1;
    }
    auto schema_grammar = *schema_g_res;

    {
        GrammarMatcher m(schema_grammar);

        // Valid JSON matching schema (note arbitrary key order & nullable "note": null)
        const std::string good =
            R"({"status":"in_progress","ticket_id":"FL-2026","note":null,"score":98.5,"verified":true,"tags":[{"key":"metal4","priority":1},{"key":"xgrammar","priority":2}]})";
        for (TokenId tid : tok.encode(good, false)) {
            auto mask = m.compute_mask(&top32k);
            verify_padding_hard_zeroed(mask);
            CHECK(mask.is_allowed(tid));
            CHECK(m.accept_token(tid));
        }
        CHECK(m.is_accepting());
        CHECK(m.accept_token(ModelConfig::eos_token_id));
        CHECK(m.is_terminated());

        // Missing required field ("tags") must forbid '}'
        m.reset();
        CHECK(m.accept_bytes(R"({"ticket_id":"AB-1234","status":"open")"));
        CHECK(!m.accept_bytes("}"));

        // Duplicate key forbidden
        m.reset();
        CHECK(m.accept_bytes(R"({"status":"open",)"));
        CHECK(!m.accept_bytes(R"("status":"closed")"));

        // Undeclared property forbidden (additionalProperties: false)
        m.reset();
        CHECK(m.accept_bytes("{"));
        CHECK(!m.accept_bytes(R"("unknown_field":1)"));

        // Invalid regex pattern in ticket_id rejected
        m.reset();
        CHECK(m.accept_bytes(R"({"ticket_id":")"));
        CHECK(!m.accept_bytes("ab-1234\"")); // Lowercase fails ^[A-Z]{2}-[0-9]{4}$
        CHECK(!m.accept_bytes("AB-123\""));  // Too few digits
        CHECK(m.accept_bytes("AB-1234\""));

        // Invalid enum value rejected
        m.reset();
        CHECK(m.accept_bytes(R"({"status":")"));
        CHECK(!m.accept_bytes("invalid\""));

        // Float rejected for integer field ("priority")
        m.reset();
        CHECK(m.accept_bytes(R"({"tags":[{"key":"k","priority":1)"));
        CHECK(!m.accept_bytes(".5"));

        // Empty array rejected (minItems: 1)
        m.reset();
        CHECK(m.accept_bytes(R"({"tags":[)"));
        CHECK(!m.accept_bytes("]"));
    }

    // -------------------------------------------------------------------------
    // Test 2b: Regression Tests — Array of Union/anyOf, maxProperties + required, min > max
    // -------------------------------------------------------------------------
    {
        // Array of Union (["string", "null"]) with minItems: 1
        const std::string union_arr_schema =
            R"({"type":"array","items":{"type":["string","null"]},"minItems":1})";
        auto ug_res = CompiledGrammar::from_json_schema(vocab_idx, union_arr_schema);
        CHECK(ug_res.has_value());
        if (ug_res) {
            GrammarMatcher um(*ug_res);
            CHECK(um.accept_bytes("["));
            auto mask = um.compute_mask(&top32k);
            CHECK(mask.allowed_count > 0);
            auto quote_tok = tok.encode("\"", false);
            auto null_tok = tok.encode("null", false);
            CHECK_EQ(quote_tok.size(), 1u);
            CHECK_EQ(null_tok.size(), 1u);
            CHECK(mask.is_allowed(quote_tok[0]));
            CHECK(mask.is_allowed(null_tok[0]));
            CHECK(!um.accept_bytes("]")); // minItems: 1
            CHECK(!um.accept_bytes("123"));
            for (TokenId tid : tok.encode(R"("hello",null,"world"])", false)) {
                auto step_mask = um.compute_mask(&top32k);
                CHECK(step_mask.is_allowed(tid));
                CHECK(um.accept_token(tid));
            }
            CHECK(um.is_accepting());
            CHECK(um.accept_token(ModelConfig::eos_token_id));
        }

        // Ambiguous anyOf inside array (both members start with '{')
        const std::string ambig_arr_schema = R"({
            "type": "array",
            "items": {
                "anyOf": [
                    {"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false},
                    {"type":"object","properties":{"b":{"type":"string"}},"required":["b"],"additionalProperties":false}
                ]
            }
        })";
        auto ag_res = CompiledGrammar::from_json_schema(vocab_idx, ambig_arr_schema);
        CHECK(ag_res.has_value());
        if (ag_res) {
            GrammarMatcher am(*ag_res);
            for (TokenId tid : tok.encode(R"([{"a":1},{"b":"ok"}])", false)) {
                auto step_mask = am.compute_mask(&top32k);
                CHECK(step_mask.is_allowed(tid));
                CHECK(am.accept_token(tid));
            }
            CHECK(am.is_accepting());
            am.reset();
            CHECK(!am.accept_bytes(R"([{"a":"wrong_type"}])"));
        }

        // additionalProperties: true + required + maxProperties: 1 must NOT deadlock on optional/extra keys
        const std::string tight_obj_schema = R"({
            "type": "object",
            "properties": {"req": {"type": "integer"}, "opt": {"type": "integer"}},
            "required": ["req"],
            "additionalProperties": true,
            "maxProperties": 1
        })";
        auto tg_res = CompiledGrammar::from_json_schema(vocab_idx, tight_obj_schema);
        CHECK(tg_res.has_value());
        if (tg_res) {
            GrammarMatcher tm(*tg_res);
            CHECK(tm.accept_bytes("{"));
            CHECK(!tm.accept_bytes(R"("opt":1})"));
            CHECK(!tm.accept_bytes(R"("extra":1})"));
            CHECK(tm.accept_bytes(R"("req":42})"));
            CHECK(tm.is_accepting());
        }

        // Compile-time min > max and required > maxProperties rejections
        CHECK(!CompiledGrammar::from_json_schema(
                   vocab_idx, R"({"type":"string","minLength":5,"maxLength":2})")
                   .has_value());
        CHECK(!CompiledGrammar::from_json_schema(
                   vocab_idx, R"({"type":"array","minItems":3,"maxItems":1})")
                   .has_value());
        CHECK(!CompiledGrammar::from_json_schema(
                   vocab_idx, R"({"type":"object","minProperties":4,"maxProperties":2})")
                   .has_value());
        CHECK(!CompiledGrammar::from_json_schema(
                   vocab_idx, R"({"type":"object","required":["a","b"],"maxProperties":1})")
                   .has_value());
    }

    // -------------------------------------------------------------------------
    // Test 3: Speculative DSpark Push/Pop State Rollback
    // -------------------------------------------------------------------------
    {
        GrammarMatcher m(schema_grammar);
        const auto prefix_toks = tok.encode(R"({"ticket_id":"MX-0040",)", false);
        for (TokenId tid : prefix_toks) CHECK(m.accept_token(tid));

        const size_t cp = m.checkpoint();
        const auto mask_before = m.compute_mask(&top32k);

        // Speculate K=4 draft tokens
        const auto draft_toks = tok.encode(R"("status":"open","verified":true)", false);
        CHECK(draft_toks.size() >= 4);
        for (size_t i = 0; i < 4; ++i) {
            CHECK(m.accept_token(draft_toks[i]));
        }
        CHECK_EQ(m.step_count(), cp + 4);

        // Simulate DSpark verification accepting 1 and rejecting 3 -> rollback(3), then full restore(cp)
        CHECK(m.rollback(3));
        CHECK_EQ(m.step_count(), cp + 1);
        CHECK(m.restore(cp));
        CHECK_EQ(m.step_count(), cp);

        // Verify bitmask after rollback is 100% bit-identical to pre-speculation bitmask!
        const auto mask_after = m.compute_mask(&top32k);
        CHECK_EQ(mask_after.allowed_count, mask_before.allowed_count);
        CHECK_EQ(mask_after.top32k_allowed_count, mask_before.top32k_allowed_count);
        CHECK(mask_after.bitmask == mask_before.bitmask);

        // Complete an alternate valid branch from rolled-back state
        const auto alt_toks = tok.encode(R"("status":"closed","tags":[{"key":"ok","priority":0}]})", false);
        for (TokenId tid : alt_toks) CHECK(m.accept_token(tid));
        CHECK(m.is_accepting());
        CHECK(m.accept_token(ModelConfig::eos_token_id));
        CHECK(m.is_terminated());
    }

    // -------------------------------------------------------------------------
    // Test 4: Mandatory Empty-Intersection Guard (Pillar 3) & Zero-NaN Guarantee
    // -------------------------------------------------------------------------
    {
        // Scenario A: Explicit adversarial token constraint strictly outside Top-32k
        std::vector<TokenId> rare_tokens;
        for (TokenId id = 150000; id < 199000 && rare_tokens.size() < 5; ++id) {
            if (!top32k.contains(id)) {
                rare_tokens.push_back(id);
            }
        }
        CHECK_EQ(rare_tokens.size(), 5u);

        auto adv_g = CompiledGrammar::from_token_whitelist(vocab_idx, rare_tokens);
        CHECK(adv_g.has_value());
        GrammarMatcher adv_m(*adv_g);

        GrammarMaskResult adv_mask = adv_m.compute_mask(&top32k);
        verify_padding_hard_zeroed(adv_mask);
        CHECK_EQ(adv_mask.allowed_count, 5u);
        CHECK_EQ(adv_mask.top32k_allowed_count, 0u);
        CHECK(adv_mask.bypass_to_full_vocab); // MUST trigger bypass!

        // apply_top32k_mask_safe MUST refuse to wipe all 32k logits to -inf (preventing NaN!)
        std::vector<float> top32k_logits(Top32kTable::kSize, 0.5f);
        CHECK(!apply_top32k_mask_safe(top32k_logits, adv_mask, top32k));

        // Bypass to full 201,088 LM head -> verify finite softmax, zero NaNs, zero padding mass!
        std::vector<float> full_logits(kGrammarPaddedVocabSize, 0.25f);
        // Set huge non-zero values on unmapped checkpoint padding rows [200,058 .. 201,087]
        // to prove hard-masking prevents any padding emission!
        for (size_t i = kGrammarValidVocabSize; i < full_logits.size(); ++i) {
            full_logits[i] = 100.0f;
        }
        apply_full_vocab_mask(full_logits, adv_mask.bitmask);

        double prob_sum = 0.0;
        CHECK(softmax_is_finite_and_normalized(full_logits, prob_sum));
        for (TokenId rid : rare_tokens) {
            CHECK(std::isfinite(full_logits[static_cast<size_t>(rid)]));
        }
        for (size_t i = kGrammarValidVocabSize; i < full_logits.size(); ++i) {
            CHECK(std::isinf(full_logits[i]) && full_logits[i] < 0.0f);
        }

        // Scenario B: Real JSON Schema CJK enum against frequency-calibrated Top-32k (non-ASCII unpinned)
        std::vector<uint64_t> english_freqs(ModelConfig::real_bpe_vocab_size, 1);
        for (uint32_t id = 0; id < ModelConfig::real_bpe_vocab_size; ++id) {
            std::string_view sv = tok.token_bytes(static_cast<TokenId>(id));
            bool pure_ascii = !sv.empty();
            for (unsigned char c : sv) {
                if (c >= 0x80u) { pure_ascii = false; break; }
            }
            if (pure_ascii) english_freqs[id] = 1000000 - id;
        }
        Top32kTable freq_top32k = tok.build_top32k_table(english_freqs, /*pin_all_single_bytes=*/false);

        const std::string cjk_schema =
            R"({"type":"object","properties":{"kanji":{"enum":["龍"]}},"required":["kanji"],"additionalProperties":false})";
        auto cjk_g = CompiledGrammar::from_json_schema(vocab_idx, cjk_schema);
        CHECK(cjk_g.has_value());
        GrammarMatcher cjk_m(*cjk_g);
        CHECK(cjk_m.accept_bytes(R"({"kanji":")"));
        auto cjk_mask = cjk_m.compute_mask(&freq_top32k);
        verify_padding_hard_zeroed(cjk_mask);
        CHECK(cjk_mask.allowed_count > 0);
        CHECK_EQ(cjk_mask.top32k_allowed_count, 0u);
        CHECK(cjk_mask.bypass_to_full_vocab);

        std::vector<float> cjk_full_logits(kGrammarPaddedVocabSize, 0.1f);
        apply_full_vocab_mask(cjk_full_logits, cjk_mask.bitmask);
        double cjk_sum = 0.0;
        CHECK(softmax_is_finite_and_normalized(cjk_full_logits, cjk_sum));

        std::cout << fmt::format(
            "[test_grammar] Empty-Intersection Guard verified (whitelist: allowed={}, top32k={}, bypass={}; "
            "CJK-enum: allowed={}, top32k={}, bypass={}; 0 NaNs)\n",
            adv_mask.allowed_count, adv_mask.top32k_allowed_count, adv_mask.bypass_to_full_vocab,
            cjk_mask.allowed_count, cjk_mask.top32k_allowed_count, cjk_mask.bypass_to_full_vocab);
    }

    // -------------------------------------------------------------------------
    // Test 5: Standalone Regex Grammar Test
    // -------------------------------------------------------------------------
    {
        auto rg = CompiledGrammar::from_regex(vocab_idx, R"(octoling-[a-z]{3}-[0-9]{2,4})");
        CHECK(rg.has_value());
        GrammarMatcher rm(*rg);
        const std::string s = "octoling-max-2026";
        for (TokenId tid : tok.encode(s, false)) {
            auto mask = rm.compute_mask(&top32k);
            CHECK(mask.is_allowed(tid));
            CHECK(rm.accept_token(tid));
        }
        CHECK(rm.is_accepting());
        CHECK(rm.accept_token(ModelConfig::eos_token_id));
        rm.reset();
        CHECK(!rm.accept_bytes("octoling-123-2026"));
    }

    // -------------------------------------------------------------------------
    // Test 6: Super Core #1 Latency Benchmark (< 150 us / token transition)
    // -------------------------------------------------------------------------
    {
        const std::string bench_payload =
            R"({"ticket_id":"MX-4096","status":"in_progress","score":142.75,"note":"Hardened Metal 4.1 inference engine on Apple M5 Max with 40 GPU cores, 614 GB/s LPDDR5X bandwidth, and zero-NaN xgrammar overlap.","verified":true,"tags":[{"key":"metal4","priority":1},{"key":"dspark","priority":2},{"key":"radix","priority":3}]})";
        const auto bench_tokens = tok.encode(bench_payload, false);

        std::vector<uint64_t> bitmask_buf(kGrammarBitmaskWords, 0ULL);
        std::vector<double> step_us;
        step_us.reserve(bench_tokens.size() + 1);

        GrammarMatcher bm(schema_grammar);
        for (TokenId tid : bench_tokens) {
            const auto s0 = std::chrono::steady_clock::now();
            auto summary = bm.compute_mask_into(bitmask_buf, &top32k);
            const bool ok = bm.accept_token(tid);
            const auto s1 = std::chrono::steady_clock::now();
            CHECK(ok);
            CHECK(summary.allowed_count > 0);
            step_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
        }
        // Final EOS step
        {
            const auto s0 = std::chrono::steady_clock::now();
            auto summary = bm.compute_mask_into(bitmask_buf, &top32k);
            const bool ok = bm.accept_token(ModelConfig::eos_token_id);
            const auto s1 = std::chrono::steady_clock::now();
            CHECK(ok);
            CHECK(summary.allowed_count > 0);
            step_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
        }

        std::vector<double> sorted_us = step_us;
        std::sort(sorted_us.begin(), sorted_us.end());
        const double mean_us =
            std::accumulate(step_us.begin(), step_us.end(), 0.0) / static_cast<double>(step_us.size());
        const double p50_us = sorted_us[sorted_us.size() / 2];
        const double p95_us = sorted_us[(sorted_us.size() * 95) / 100];
        const double max_us = sorted_us.back();

        std::cout << fmt::format(
            "[test_grammar] Latency over {} tokens (cold matcher): mean={:.1f} us, p50={:.1f} us, p95={:.1f} us, max={:.1f} us (budget < 150 us)\n",
            step_us.size(), mean_us, p50_us, p95_us, max_us);

        CHECK(mean_us < 150.0);
        CHECK(p50_us < 150.0);
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_grammar: all assertions passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_grammar: " << g_failures << " failure(s).\n";
    return 1;
}
