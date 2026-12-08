#pragma once

#include "octoling/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace octoling {

// -----------------------------------------------------------------------------
// Exact Inkling 2 Mini Special Token IDs (verified against model/tokenizer_config.json)
// Vocab layout:
//   [0 .. 199,997]       : 199,998 real ByteLevel BPE tokens
//   [199,998 .. 200,057] : 60 special/control/tool/image tokens
//   [200,058 .. 201,023] : 966 unmapped checkpoint padding rows (NEVER emitted!)
//   [201,024 .. 201,087] : 64 kernel-alignment padding rows (NEVER emitted!)
// -----------------------------------------------------------------------------
namespace special_tokens {
inline constexpr TokenId kUnused                = 199998; // <|unused|>
inline constexpr TokenId kEndOfText             = 199999; // <|endoftext|> (pad_token_id)
inline constexpr TokenId kMessageUser           = 200000; // <|message_user|>
inline constexpr TokenId kMessageModel          = 200001; // <|message_model|>
inline constexpr TokenId kMessageSystem         = 200002; // <|message_system|>
inline constexpr TokenId kMessageTool           = 200003; // <|message_tool|>
inline constexpr TokenId kContentText           = 200004; // <|content_text|>
inline constexpr TokenId kContentImage          = 200005; // <|content_image|>
inline constexpr TokenId kModelEndSampling      = 200006; // <|content_model_end_sampling|> (eos_token_id)
inline constexpr TokenId kContentThinking       = 200008; // <|content_thinking|>
inline constexpr TokenId kEndMessage            = 200010; // <|end_message|>
inline constexpr TokenId kContentToolError      = 200022; // <|content_tool_error|>
inline constexpr TokenId kContentXml            = 200024; // <|content_xml|>
inline constexpr TokenId kBeginOfText           = 200028; // <|begin_of_text|>
inline constexpr TokenId kContentInvokeToolJson = 200049; // <|content_invoke_tool_json|>
inline constexpr TokenId kImagePlaceholder      = 200054; // <|unused_200054|> (active image_token)
inline constexpr TokenId kContentInvokeToolText = 200057; // <|content_invoke_tool_text|>
} // namespace special_tokens

// -----------------------------------------------------------------------------
// Top-32k Draft Head Remap Table (128 KB LUT + 201,088-bit SLC Bitmap)
// Pins all 60 special/tool tokens [199,998..200,057] + ASCII JSON structural
// delimiters + highest-frequency BPE tokens. Strictly excludes [200,058..201,087].
// -----------------------------------------------------------------------------
struct Top32kTable {
    static constexpr uint32_t kSize = MtpConfig::top32k_vocab; // 32,768
    static constexpr size_t kBitmaskWords = (ModelConfig::padded_vocab_size + 63) / 64; // 3,142

    // 128 KB exact cacheline-aligned compact_id -> full_vocab_id remap LUT
    alignas(kCachelineSize) std::array<uint32_t, kSize> compact_to_full{};

    // Reverse lookup: full_vocab_id [0..200,057] -> compact_id [0..32,767] or -1
    std::vector<int32_t> full_to_compact;

    // 201,088-bit bitmap (3,142 x uint64_t); bits >= 200,058 are always 0
    std::vector<uint64_t> bitmap;

    [[nodiscard]] bool contains(TokenId full_id) const noexcept {
        if (full_id < 0 || static_cast<uint32_t>(full_id) >= ModelConfig::real_vocab_end) {
            return false;
        }
        return full_to_compact[static_cast<size_t>(full_id)] >= 0;
    }

    [[nodiscard]] int32_t to_compact(TokenId full_id) const noexcept {
        if (full_id < 0 || static_cast<uint32_t>(full_id) >= ModelConfig::real_vocab_end) {
            return -1;
        }
        return full_to_compact[static_cast<size_t>(full_id)];
    }

    [[nodiscard]] TokenId to_full(uint32_t compact_id) const noexcept {
        if (compact_id >= kSize) return -1;
        return static_cast<TokenId>(compact_to_full[compact_id]);
    }

    [[nodiscard]] static constexpr size_t lut_bytes() noexcept {
        return sizeof(compact_to_full); // 131,072 bytes = 128 KiB
    }
};

static_assert(Top32kTable::lut_bytes() == 131072, "Top32k LUT must be exactly 128 KiB");

// -----------------------------------------------------------------------------
// Chat Template & Structured Tool-Call Data Types (matching model/chat_template.jinja)
// -----------------------------------------------------------------------------
struct ContentPart {
    enum class Type : uint8_t {
        Text = 0,
        Image = 1,
    };

    Type type = Type::Text;
    std::string text;
    std::string image_url;
    std::string image_base64;
    std::string media_type;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string (canonicalized with sorted keys on render)
};

struct ChatMessage {
    std::string role; // "system", "user", "assistant", "tool"
    std::optional<std::string> name;
    std::optional<std::string> tool_call_id;
    std::string content;               // Used when parts is empty
    std::vector<ContentPart> parts;    // Multimodal/multi-part content
    std::optional<std::string> reasoning_content;
    std::vector<ToolCall> tool_calls;
};

struct ToolDefinition {
    std::string type = "function";
    std::string name;
    std::string description;
    std::string parameters_json = "{}";
};

struct ChatTemplateOptions {
    // Effort level: either named ("none","minimal","low","medium","high","xhigh","max")
    // or numeric in [0.0, 0.99]. Defaults to 0.9 ("high") matching chat_template.jinja.
    std::optional<std::string> reasoning_effort_name;
    std::optional<double> reasoning_effort_value;
    std::vector<ToolDefinition> tools;
};

struct ParsedAssistantResponse {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// -----------------------------------------------------------------------------
// Stateful Incremental UTF-8 Decoder (for split multi-byte BPE tokens over SSE)
// -----------------------------------------------------------------------------
class Utf8StreamDecoder {
public:
    [[nodiscard]] std::string push(std::string_view raw_bytes);
    [[nodiscard]] std::string flush();
    void reset() noexcept { pending_.clear(); }

private:
    std::string pending_;
};

// -----------------------------------------------------------------------------
// Native C++23 Tiktoken BPE Tokenizer + Inkling 2 Chat Template
// -----------------------------------------------------------------------------
class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Load from model directory containing tiktoken/tokenizer.model + tokenizer_config.json
    [[nodiscard]] static Result<Tokenizer> load(const std::filesystem::path& model_dir);

    // Load from explicit file paths
    [[nodiscard]] static Result<Tokenizer> load(
        const std::filesystem::path& tiktoken_model_path,
        const std::filesystem::path& tokenizer_config_path);

    // Cross-check every single BPE token [0..199,997] and special token [199,998..200,057]
    // against HuggingFace model/tokenizer.json (verifies 0 mismatches).
    [[nodiscard]] Status verify_against_tokenizer_json(
        const std::filesystem::path& tokenizer_json_path) const;

    // Thread-safe exact o200k-style regex pre-tokenization + byte-level BPE encoding.
    // Never emits any token ID >= 200,058 (ModelConfig::real_vocab_end).
    [[nodiscard]] std::vector<TokenId> encode(
        std::string_view text,
        bool allow_special_tokens = true) const;

    // Decode token sequence back into raw UTF-8 bytes.
    // Unmapped padding IDs >= 200,058 are ignored safely.
    [[nodiscard]] std::string decode(
        std::span<const TokenId> tokens,
        bool skip_special_tokens = false) const;

    // Raw byte sequence of a single valid token ID [0..200,057] (empty if out of range).
    [[nodiscard]] std::string_view token_bytes(TokenId id) const noexcept;

    // Lookup special token ID by exact string (e.g. "<|content_model_end_sampling|>").
    [[nodiscard]] std::optional<TokenId> special_token_id(std::string_view text) const noexcept;

    [[nodiscard]] static constexpr bool is_valid_token(TokenId id) noexcept {
        return id >= 0 && static_cast<uint32_t>(id) < ModelConfig::real_vocab_end;
    }

    [[nodiscard]] static constexpr bool is_special_token(TokenId id) noexcept {
        return id >= static_cast<TokenId>(ModelConfig::special_vocab_start) &&
               static_cast<uint32_t>(id) < ModelConfig::real_vocab_end;
    }

    [[nodiscard]] static constexpr bool is_bpe_token(TokenId id) noexcept {
        return id >= 0 && static_cast<uint32_t>(id) < ModelConfig::real_bpe_vocab_size;
    }

    [[nodiscard]] uint32_t vocab_size() const noexcept { return ModelConfig::real_vocab_end; }
    [[nodiscard]] uint32_t bpe_vocab_size() const noexcept { return ModelConfig::real_bpe_vocab_size; }
    [[nodiscard]] TokenId eos_token_id() const noexcept;
    [[nodiscard]] TokenId pad_token_id() const noexcept;
    [[nodiscard]] TokenId end_message_token_id() const noexcept;
    [[nodiscard]] TokenId image_token_id() const noexcept;
    [[nodiscard]] uint32_t model_max_length() const noexcept;

    // Render multi-turn messages + tools + reasoning_effort matching model/chat_template.jinja.
    [[nodiscard]] Result<std::string> render_chat_template(
        std::span<const ChatMessage> messages,
        const ChatTemplateOptions& opts = {}) const;

    // Parse raw model output containing <|content_thinking|>, <|content_text|>,
    // <|content_invoke_tool_json|>, <|end_message|>, <|content_model_end_sampling|>.
    [[nodiscard]] static ParsedAssistantResponse parse_assistant_response(std::string_view raw_text);

    // Build Top-32k remap table for DSpark draft head:
    // - Always pins all 60 special/tool/image tokens [199,998..200,057]
    // - Always pins ASCII JSON structural delimiters ({ } [ ] : , " \ - . 0-9 whitespace)
    // - If pin_all_single_bytes is true (default), pins all 256 byte tokens [0..255]
    // - Fills remaining slots up to 32,768 using token_frequencies (if non-empty, size >= 199,998)
    //   or ascending BPE rank (highest training frequency) otherwise.
    [[nodiscard]] Top32kTable build_top32k_table(
        std::span<const uint64_t> token_frequencies = {},
        bool pin_all_single_bytes = true) const;

    // Canonicalize a JSON string with sorted object keys and compact separators (",", ":").
    [[nodiscard]] static Result<std::string> canonicalize_json(std::string_view json_text);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace octoling
