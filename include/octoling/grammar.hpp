#pragma once

#include "octoling/tokenizer.hpp"
#include "octoling/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace octoling {

// -----------------------------------------------------------------------------
// Grammar Bitmask Constants (hard-zeroing [200,058 .. 201,087])
// -----------------------------------------------------------------------------
inline constexpr uint32_t kGrammarValidVocabSize  = ModelConfig::real_vocab_end;   // 200,058
inline constexpr uint32_t kGrammarPaddedVocabSize = ModelConfig::padded_vocab_size;// 201,088
inline constexpr size_t   kGrammarBitmaskWords    = (kGrammarPaddedVocabSize + 63) / 64; // 3,142
inline constexpr size_t   kGrammarLastValidWord   = kGrammarValidVocabSize / 64;   // 3,125
inline constexpr uint64_t kGrammarLastValidMask   = (1ULL << (kGrammarValidVocabSize % 64)) - 1ULL;

// Zero-allocation summary returned by GrammarMatcher::compute_mask_into().
struct GrammarMaskSummary {
    uint32_t allowed_count = 0;         // popcount(bitmask) over [0 .. 200,057]
    uint32_t top32k_allowed_count = 0;  // popcount(bitmask & top32k.bitmap)
    bool bypass_to_full_vocab = false;  // Mandatory Empty-Intersection Guard (Pillar 3)
    bool is_terminated = false;         // True if grammar has accepted a stop token
};

// Full bitmask result with Empty-Intersection Guard metadata.
struct GrammarMaskResult {
    // 3,142 x uint64_t = 25,136 B (201,088 bits). Bits [200,058 .. 201,087] are ALWAYS 0.
    std::vector<uint64_t> bitmask;
    uint32_t allowed_count = 0;
    uint32_t top32k_allowed_count = 0;
    bool bypass_to_full_vocab = false;
    bool is_terminated = false;

    [[nodiscard]] bool is_allowed(TokenId id) const noexcept {
        if (id < 0 || static_cast<uint32_t>(id) >= kGrammarValidVocabSize) {
            return false;
        }
        const size_t word = static_cast<size_t>(id) >> 6;
        const uint64_t bit = 1ULL << (static_cast<uint32_t>(id) & 63u);
        return word < bitmask.size() && ((bitmask[word] & bit) != 0);
    }
};

// -----------------------------------------------------------------------------
// Precompiled Vocabulary Index (built once per Tokenizer, shared read-only)
// Classifies all 200,058 tokens into context-independent bitmasks and first-byte
// buckets so Super Core #1 computes full 201k bitmasks in < 150 us/token.
// -----------------------------------------------------------------------------
class VocabGrammarIndex {
public:
    ~VocabGrammarIndex();
    VocabGrammarIndex(const VocabGrammarIndex&) = delete;
    VocabGrammarIndex& operator=(const VocabGrammarIndex&) = delete;

    [[nodiscard]] static Result<std::shared_ptr<const VocabGrammarIndex>> build(
        const Tokenizer& tokenizer);

    [[nodiscard]] uint32_t vocab_size() const noexcept { return kGrammarValidVocabSize; }
    [[nodiscard]] std::string_view token_bytes(TokenId id) const noexcept;

    struct Impl;
    const Impl& impl() const noexcept { return *impl_; }

private:
    explicit VocabGrammarIndex(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Immutable Compiled Grammar (JSON, JSON Schema, Regex, or Token Whitelist)
// Thread-safe; instantiate one GrammarMatcher per concurrent generation stream.
// -----------------------------------------------------------------------------
class CompiledGrammar {
public:
    ~CompiledGrammar();
    CompiledGrammar(const CompiledGrammar&) = delete;
    CompiledGrammar& operator=(const CompiledGrammar&) = delete;

    // Arbitrary valid RFC 8259 JSON value (object, array, string, number, boolean, null).
    [[nodiscard]] static Result<std::shared_ptr<const CompiledGrammar>> from_json(
        std::shared_ptr<const VocabGrammarIndex> index,
        std::vector<TokenId> stop_tokens = {
            ModelConfig::eos_token_id,
            ModelConfig::end_message_token_id,
        });

    // Strict JSON Schema compiler supporting:
    //   type (single or union array), properties, required, additionalProperties
    //   (bool or schema), items, minItems, maxItems, enum, const, pattern,
    //   minLength, maxLength, anyOf, oneOf, $defs/definitions + local $ref.
    [[nodiscard]] static Result<std::shared_ptr<const CompiledGrammar>> from_json_schema(
        std::shared_ptr<const VocabGrammarIndex> index,
        std::string_view schema_json,
        std::vector<TokenId> stop_tokens = {
            ModelConfig::eos_token_id,
            ModelConfig::end_message_token_id,
        });

    // Byte-level regex DFA constraint (supports literals, '.', [...], [^...], \d, \w, \s,
    // quantifiers *, +, ?, {m,n}, alternation |, grouping (...), escapes).
    [[nodiscard]] static Result<std::shared_ptr<const CompiledGrammar>> from_regex(
        std::shared_ptr<const VocabGrammarIndex> index,
        std::string_view regex_pattern,
        std::vector<TokenId> stop_tokens = {ModelConfig::eos_token_id});

    // Explicit token-ID whitelist constraint (e.g. for custom constrained decoding or
    // adversarial empty-intersection verification).
    [[nodiscard]] static Result<std::shared_ptr<const CompiledGrammar>> from_token_whitelist(
        std::shared_ptr<const VocabGrammarIndex> index,
        std::span<const TokenId> allowed_tokens,
        bool repeat = false,
        std::vector<TokenId> stop_tokens = {ModelConfig::eos_token_id});

    struct Impl;
    const Impl& impl() const noexcept { return *impl_; }

private:
    explicit CompiledGrammar(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Per-Stream Stateful Grammar Matcher with O(1) Push/Pop Speculative Rollback
// Designed for Super Core #1 (< 150 us per token transition).
// -----------------------------------------------------------------------------
class GrammarMatcher {
public:
    explicit GrammarMatcher(std::shared_ptr<const CompiledGrammar> grammar);
    ~GrammarMatcher();
    GrammarMatcher(GrammarMatcher&&) noexcept;
    GrammarMatcher& operator=(GrammarMatcher&&) noexcept;
    GrammarMatcher(const GrammarMatcher&) = delete;
    GrammarMatcher& operator=(const GrammarMatcher&) = delete;

    // Compute the 201,088-bit allowed token bitmask + Empty-Intersection Guard.
    // If top32k != nullptr, computes popcount(V_allowed & Top32k_bitmap) and sets
    // bypass_to_full_vocab = (top32k_allowed_count == 0 && allowed_count > 0).
    [[nodiscard]] GrammarMaskResult compute_mask(const Top32kTable* top32k = nullptr) const;

    // Zero-allocation hot-path mask computation directly into a caller-owned
    // 3,142-word buffer (e.g., SLC-resident staging buffer on Super Core #1).
    [[nodiscard]] GrammarMaskSummary compute_mask_into(
        std::span<uint64_t> out_bitmask,
        const Top32kTable* top32k = nullptr) const;

    // Advance the FSM by one token, pushing prior state onto the rollback stack.
    // Returns false (leaving state unchanged) if token is disallowed by the grammar.
    [[nodiscard]] bool accept_token(TokenId id);

    // Advance the FSM by raw UTF-8 bytes as a single rollback unit.
    [[nodiscard]] bool accept_bytes(std::string_view bytes);

    // O(1) rollback of the last num_tokens accepted steps (for DSpark draft rejection).
    [[nodiscard]] bool rollback(size_t num_tokens);

    // Speculative checkpoint/restore helpers.
    [[nodiscard]] size_t checkpoint() const noexcept;
    [[nodiscard]] bool restore(size_t checkpoint_depth);

    void reset();

    [[nodiscard]] bool is_terminated() const noexcept;
    [[nodiscard]] bool is_accepting() const noexcept;
    [[nodiscard]] size_t step_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Crash-Free Logit Masking Helpers (Zero softmax(-inf) = NaN Guarantee)
// -----------------------------------------------------------------------------

// Applies a 201,088-bit bitmask to full-vocab logits [0..logits.size()).
// Always hard-masks padding IDs >= 200,058 to -inf.
void apply_full_vocab_mask(
    std::span<float> logits,
    std::span<const uint64_t> bitmask) noexcept;

// Applies grammar mask to Top-32k draft head logits ONLY when the Empty-Intersection
// Guard confirms top32k_allowed_count > 0.
// Returns true if mask was applied safely; returns false immediately (without masking
// all logits to -inf) when mask.bypass_to_full_vocab is true, instructing the caller
// to bypass to the full 201k head (or K_eff = 0).
[[nodiscard]] bool apply_top32k_mask_safe(
    std::span<float> top32k_logits,
    const GrammarMaskResult& mask,
    const Top32kTable& top32k) noexcept;

} // namespace octoling
