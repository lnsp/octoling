#include "octoling/tokenizer.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <fmt/format.h>
#include <simdjson.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace octoling {

namespace {

// Exact pre-tokenization pattern from model/tokenizer.json (o200k_base-style).
constexpr const char* kPreTokenizePattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr uint32_t kInvalidRank = std::numeric_limits<uint32_t>::max();

struct TokenSpan {
    uint32_t offset = 0;
    uint32_t length = 0;
};

// Fast 64-bit FNV-1a / Murmur-finalized hash for short byte strings
[[nodiscard]] inline uint64_t hash_bytes(std::string_view sv) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

// Flat open-addressing hash table mapping raw token byte slices -> BPE rank [0..199,997].
class FlatBpeRankTable {
public:
    static constexpr uint32_t kEmptySlot = std::numeric_limits<uint32_t>::max();
    static constexpr size_t kTableSize = 1ULL << 19; // 524,288 slots (~0.38 load for 199,998 tokens)
    static constexpr size_t kTableMask = kTableSize - 1;

    FlatBpeRankTable() : slots_(kTableSize, kEmptySlot) {}

    void build(const std::string& arena, const std::vector<TokenSpan>& spans, uint32_t count) {
        arena_ = &arena;
        spans_ = &spans;
        std::fill(slots_.begin(), slots_.end(), kEmptySlot);
        for (uint32_t id = 0; id < count; ++id) {
            std::string_view sv(arena.data() + spans[id].offset, spans[id].length);
            size_t idx = static_cast<size_t>(hash_bytes(sv)) & kTableMask;
            while (slots_[idx] != kEmptySlot) {
                idx = (idx + 1) & kTableMask;
            }
            slots_[idx] = id;
        }
    }

    [[nodiscard]] inline uint32_t find(std::string_view sv) const noexcept {
        size_t idx = static_cast<size_t>(hash_bytes(sv)) & kTableMask;
        while (true) {
            const uint32_t id = slots_[idx];
            if (id == kEmptySlot) {
                return kInvalidRank;
            }
            const TokenSpan& sp = (*spans_)[id];
            if (sp.length == sv.size() &&
                std::memcmp(arena_->data() + sp.offset, sv.data(), sp.length) == 0) {
                return id;
            }
            idx = (idx + 1) & kTableMask;
        }
    }

private:
    const std::string* arena_ = nullptr;
    const std::vector<TokenSpan>* spans_ = nullptr;
    std::vector<uint32_t> slots_;
};

// Fast standard Base64 decoder
[[nodiscard]] Result<std::string> decode_base64(std::string_view b64) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> tbl{};
        tbl.fill(-1);
        for (int i = 'A'; i <= 'Z'; ++i) tbl[i] = static_cast<int8_t>(i - 'A');
        for (int i = 'a'; i <= 'z'; ++i) tbl[i] = static_cast<int8_t>(26 + (i - 'a'));
        for (int i = '0'; i <= '9'; ++i) tbl[i] = static_cast<int8_t>(52 + (i - '0'));
        tbl[static_cast<unsigned char>('+')] = 62;
        tbl[static_cast<unsigned char>('/')] = 63;
        return tbl;
    }();

    std::string out;
    out.reserve((b64.size() * 3) / 4);

    uint32_t accum = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=') break;
        int8_t val = kDec[c];
        if (val < 0) {
            return make_error(ErrorCode::InvalidArgument, "Invalid base64 character in tokenizer.model");
        }
        accum = (accum << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((accum >> bits) & 0xFFu));
        }
    }
    return out;
}

// GPT-2 ByteLevel unicode-codepoint -> raw byte reverse mapping (for verifying model/tokenizer.json)
[[nodiscard]] std::unordered_map<uint32_t, uint8_t> build_hf_bytelevel_unicode_to_byte() {
    std::vector<uint8_t> bs;
    bs.reserve(256);
    for (int b = '!'; b <= '~'; ++b) bs.push_back(static_cast<uint8_t>(b));
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(static_cast<uint8_t>(b));
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(static_cast<uint8_t>(b));

    std::vector<uint32_t> cs(bs.begin(), bs.end());
    std::array<bool, 256> seen{};
    for (uint8_t b : bs) seen[b] = true;

    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!seen[static_cast<size_t>(b)]) {
            bs.push_back(static_cast<uint8_t>(b));
            cs.push_back(256u + extra++);
        }
    }

    std::unordered_map<uint32_t, uint8_t> rev;
    rev.reserve(256);
    for (size_t i = 0; i < bs.size(); ++i) {
        rev[cs[i]] = bs[i];
    }
    return rev;
}

[[nodiscard]] Result<std::string> decode_hf_bytelevel_str(
    std::string_view utf8_str,
    const std::unordered_map<uint32_t, uint8_t>& u2b)
{
    std::string raw;
    raw.reserve(utf8_str.size());
    size_t i = 0;
    while (i < utf8_str.size()) {
        uint8_t b0 = static_cast<uint8_t>(utf8_str[i]);
        uint32_t cp = 0;
        size_t len = 0;
        if ((b0 & 0x80u) == 0) {
            cp = b0;
            len = 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < utf8_str.size()) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(utf8_str[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < utf8_str.size()) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<uint8_t>(utf8_str[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(utf8_str[i + 2]) & 0x3Fu);
            len = 3;
        } else {
            return make_error(ErrorCode::InvalidArgument, "Invalid UTF-8 in HuggingFace vocab entry");
        }
        auto it = u2b.find(cp);
        if (it == u2b.end()) {
            return make_error(ErrorCode::InvalidArgument,
                              fmt::format("Unmapped ByteLevel codepoint U+{:04X}", cp));
        }
        raw.push_back(static_cast<char>(it->second));
        i += len;
    }
    return raw;
}

// JSON string escaping (RFC 8259)
void append_json_string(std::string& out, std::string_view s) {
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

void serialize_simdjson_canonical(std::string& out, simdjson::dom::element elem) {
    switch (elem.type()) {
        case simdjson::dom::element_type::OBJECT: {
            simdjson::dom::object obj = elem.get_object().value();
            std::vector<std::pair<std::string_view, simdjson::dom::element>> entries;
            for (auto field : obj) {
                entries.emplace_back(field.key, field.value);
            }
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            out.push_back('{');
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i > 0) out.push_back(',');
                append_json_string(out, entries[i].first);
                out.push_back(':');
                serialize_simdjson_canonical(out, entries[i].second);
            }
            out.push_back('}');
            break;
        }
        case simdjson::dom::element_type::ARRAY: {
            simdjson::dom::array arr = elem.get_array().value();
            out.push_back('[');
            bool first = true;
            for (simdjson::dom::element child : arr) {
                if (!first) out.push_back(',');
                first = false;
                serialize_simdjson_canonical(out, child);
            }
            out.push_back(']');
            break;
        }
        case simdjson::dom::element_type::STRING: {
            append_json_string(out, elem.get_string().value());
            break;
        }
        case simdjson::dom::element_type::INT64: {
            out.append(fmt::format("{}", elem.get_int64().value()));
            break;
        }
        case simdjson::dom::element_type::UINT64: {
            out.append(fmt::format("{}", elem.get_uint64().value()));
            break;
        }
        case simdjson::dom::element_type::DOUBLE: {
            double v = elem.get_double().value();
            std::string s = fmt::format("{}", v);
            // Match Python/JSON float formatting if it represents an integer-valued float
            if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
                s.find('E') == std::string::npos) {
                s.append(".0");
            }
            out.append(s);
            break;
        }
        case simdjson::dom::element_type::BOOL: {
            out.append(elem.get_bool().value() ? "true" : "false");
            break;
        }
        case simdjson::dom::element_type::NULL_VALUE: {
            out.append("null");
            break;
        }
        default: {
            out.append("null");
            break;
        }
    }
}

[[nodiscard]] std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && (sv[start] == ' ' || sv[start] == '\t' || sv[start] == '\r' || sv[start] == '\n')) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && (sv[end - 1] == ' ' || sv[end - 1] == '\t' || sv[end - 1] == '\r' || sv[end - 1] == '\n')) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

// RFC 3629 strict UTF-8 single-codepoint validation.
// Returns length (1..4) if a complete valid UTF-8 codepoint starts at data[pos],
// 0 if bytes at data[pos..len) are an incomplete valid prefix (caller should wait for more),
// or -1 if data[pos] starts an invalid UTF-8 sequence.
[[nodiscard]] int classify_utf8_at(const char* data, size_t len, size_t pos) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(data[pos]);
    if (b0 < 0x80u) return 1;

    // 2-byte: C2..DF, 80..BF
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (pos + 1 >= len) return 0;
        const uint8_t b1 = static_cast<uint8_t>(data[pos + 1]);
        return ((b1 & 0xC0u) == 0x80u) ? 2 : -1;
    }

    // 3-byte: E0..EF (reject overlong E0 80..9F and UTF-16 surrogates ED A0..BF)
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (pos + 1 >= len) return 0;
        const uint8_t b1 = static_cast<uint8_t>(data[pos + 1]);
        if ((b1 & 0xC0u) != 0x80u) return -1;
        if (b0 == 0xE0u && b1 < 0xA0u) return -1;
        if (b0 == 0xEDu && b1 >= 0xA0u) return -1;
        if (pos + 2 >= len) return 0;
        const uint8_t b2 = static_cast<uint8_t>(data[pos + 2]);
        return ((b2 & 0xC0u) == 0x80u) ? 3 : -1;
    }

    // 4-byte: F0..F4 (reject overlong F0 80..8F and > U+10FFFF F4 90..BF)
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (pos + 1 >= len) return 0;
        const uint8_t b1 = static_cast<uint8_t>(data[pos + 1]);
        if ((b1 & 0xC0u) != 0x80u) return -1;
        if (b0 == 0xF0u && b1 < 0x90u) return -1;
        if (b0 == 0xF4u && b1 >= 0x90u) return -1;
        if (pos + 2 >= len) return 0;
        const uint8_t b2 = static_cast<uint8_t>(data[pos + 2]);
        if ((b2 & 0xC0u) != 0x80u) return -1;
        if (pos + 3 >= len) return 0;
        const uint8_t b3 = static_cast<uint8_t>(data[pos + 3]);
        return ((b3 & 0xC0u) == 0x80u) ? 4 : -1;
    }

    return -1;
}

[[nodiscard]] bool is_valid_utf8(std::string_view sv) noexcept {
    size_t i = 0;
    const size_t n = sv.size();
    while (i < n) {
        const uint8_t b = static_cast<uint8_t>(sv[i]);
        if (b < 0x80u) {
            ++i;
            continue;
        }
        const int cl = classify_utf8_at(sv.data(), n, i);
        if (cl <= 0) return false;
        i += static_cast<size_t>(cl);
    }
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Utf8StreamDecoder
// -----------------------------------------------------------------------------
std::string Utf8StreamDecoder::push(std::string_view raw_bytes) {
    pending_.append(raw_bytes);
    if (pending_.empty()) return {};

    std::string out;
    out.reserve(pending_.size());

    size_t pos = 0;
    const size_t n = pending_.size();
    while (pos < n) {
        const int cl = classify_utf8_at(pending_.data(), n, pos);
        if (cl > 0) {
            out.append(pending_.data() + pos, static_cast<size_t>(cl));
            pos += static_cast<size_t>(cl);
        } else if (cl == 0) {
            // Incomplete valid UTF-8 prefix at tail: hold in pending_ until next chunk
            break;
        } else {
            // Invalid UTF-8 byte sequence: emit U+FFFD replacement character and advance 1 byte
            out.append("\xEF\xBF\xBD");
            ++pos;
        }
    }

    if (pos > 0) {
        pending_.erase(0, pos);
    }
    return out;
}

std::string Utf8StreamDecoder::flush() {
    if (pending_.empty()) return {};
    // Replace any remaining incomplete trailing UTF-8 bytes with U+FFFD
    std::string out = "\xEF\xBF\xBD";
    pending_.clear();
    return out;
}

// -----------------------------------------------------------------------------
// Tokenizer::Impl
// -----------------------------------------------------------------------------
struct Tokenizer::Impl {
    std::string token_arena;
    std::vector<TokenSpan> spans; // size == ModelConfig::real_vocab_end (200,058)
    FlatBpeRankTable bpe_table;
    std::array<TokenId, 256> single_byte_id{};

    // Special tokens [199,998 .. 200,057]
    std::unordered_map<std::string, TokenId> special_str_to_id;
    std::array<bool, 256> special_first_byte{};
    size_t max_special_len = 0;

    TokenId eos_id = ModelConfig::eos_token_id;
    TokenId pad_id = ModelConfig::pad_token_id;
    TokenId end_message_id = ModelConfig::end_message_token_id;
    TokenId image_id = ModelConfig::image_token_id;
    uint32_t max_length = ModelConfig::max_seq_len;

    pcre2_code* pre_regex = nullptr;
    bool jit_available = false;

    ~Impl() {
        if (pre_regex != nullptr) {
            pcre2_code_free(pre_regex);
            pre_regex = nullptr;
        }
    }

    [[nodiscard]] std::string_view token_sv(uint32_t id) const noexcept {
        if (id >= spans.size()) return {};
        const TokenSpan& sp = spans[id];
        return std::string_view(token_arena.data() + sp.offset, sp.length);
    }

    // Exact tiktoken byte-pair encoding for a single pre-tokenized byte piece.
    void bpe_encode_piece(std::string_view piece, std::vector<TokenId>& out) const {
        if (piece.empty()) return;

        // Fast path 1: single byte
        if (piece.size() == 1) {
            out.push_back(single_byte_id[static_cast<uint8_t>(piece[0])]);
            return;
        }

        // Fast path 2: whole piece exists directly in BPE vocab [0..199,997]
        if (const uint32_t direct = bpe_table.find(piece); direct != kInvalidRank) {
            out.push_back(static_cast<TokenId>(direct));
            return;
        }

        // Fast path 3: short piece (<= 128 bytes) — zero-allocation stack array
        if (piece.size() <= 128) {
            struct Part {
                uint16_t pos;
                uint32_t rank;
            };
            std::array<Part, 130> parts;
            size_t count = piece.size();
            for (size_t i = 0; i <= count; ++i) {
                parts[i].pos = static_cast<uint16_t>(i);
                parts[i].rank = kInvalidRank;
            }
            for (size_t i = 0; i + 1 < count; ++i) {
                parts[i].rank = bpe_table.find(piece.substr(i, 2));
            }

            while (count > 1) {
                uint32_t best_rank = kInvalidRank;
                size_t best_idx = 0;
                for (size_t i = 0; i + 1 < count; ++i) {
                    if (parts[i].rank < best_rank) {
                        best_rank = parts[i].rank;
                        best_idx = i;
                    }
                }
                if (best_rank == kInvalidRank) break;

                // Remove parts[best_idx + 1] (merging piece[best_idx] with piece[best_idx + 1])
                for (size_t i = best_idx + 1; i < count; ++i) {
                    parts[i] = parts[i + 1];
                }
                --count;

                // Update rank of merged pair with its new right neighbor
                if (best_idx + 1 < count) {
                    parts[best_idx].rank = bpe_table.find(
                        piece.substr(parts[best_idx].pos,
                                     parts[best_idx + 2].pos - parts[best_idx].pos));
                } else {
                    parts[best_idx].rank = kInvalidRank;
                }

                // Update rank of left neighbor with newly merged part
                if (best_idx > 0) {
                    parts[best_idx - 1].rank = bpe_table.find(
                        piece.substr(parts[best_idx - 1].pos,
                                     parts[best_idx + 1].pos - parts[best_idx - 1].pos));
                }
            }

            for (size_t i = 0; i < count; ++i) {
                std::string_view sub = piece.substr(parts[i].pos, parts[i + 1].pos - parts[i].pos);
                uint32_t id = (sub.size() == 1)
                                  ? static_cast<uint32_t>(single_byte_id[static_cast<uint8_t>(sub[0])])
                                  : bpe_table.find(sub);
                out.push_back(static_cast<TokenId>(id));
            }
            return;
        }

        // General path: O(L log L) doubly-linked list + min-heap for very long pieces (> 128 B)
        struct Node {
            uint32_t pos;
            uint32_t len;
            int32_t prev;
            int32_t next;
            uint32_t gen;
            bool alive;
        };
        const size_t n = piece.size();
        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = Node{
                .pos = static_cast<uint32_t>(i),
                .len = 1,
                .prev = static_cast<int32_t>(i) - 1,
                .next = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1,
                .gen = 0,
                .alive = true,
            };
        }

        struct Candidate {
            uint32_t rank;
            uint32_t pos;
            int32_t left;
            uint32_t left_gen;
            int32_t right;
            uint32_t right_gen;

            bool operator>(const Candidate& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return pos > o.pos; // leftmost tie-break
            }
        };

        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t r = bpe_table.find(piece.substr(i, 2));
            if (r != kInvalidRank) {
                pq.push(Candidate{r, static_cast<uint32_t>(i),
                                  static_cast<int32_t>(i), 0,
                                  static_cast<int32_t>(i + 1), 0});
            }
        }

        while (!pq.empty()) {
            Candidate c = pq.top();
            pq.pop();
            Node& ln = nodes[static_cast<size_t>(c.left)];
            Node& rn = nodes[static_cast<size_t>(c.right)];
            if (!ln.alive || !rn.alive || ln.gen != c.left_gen || rn.gen != c.right_gen ||
                ln.next != c.right) {
                continue;
            }

            // Merge right into left
            ln.len += rn.len;
            ln.next = rn.next;
            ln.gen += 1;
            rn.alive = false;
            if (ln.next != -1) {
                nodes[static_cast<size_t>(ln.next)].prev = c.left;
            }

            if (ln.prev != -1) {
                const Node& pn = nodes[static_cast<size_t>(ln.prev)];
                uint32_t r = bpe_table.find(piece.substr(pn.pos, pn.len + ln.len));
                if (r != kInvalidRank) {
                    pq.push(Candidate{r, pn.pos, ln.prev, pn.gen, c.left, ln.gen});
                }
            }
            if (ln.next != -1) {
                const Node& nn = nodes[static_cast<size_t>(ln.next)];
                uint32_t r = bpe_table.find(piece.substr(ln.pos, ln.len + nn.len));
                if (r != kInvalidRank) {
                    pq.push(Candidate{r, ln.pos, c.left, ln.gen, ln.next, nn.gen});
                }
            }
        }

        for (int32_t cur = 0; cur != -1; cur = nodes[static_cast<size_t>(cur)].next) {
            const Node& nd = nodes[static_cast<size_t>(cur)];
            std::string_view sub = piece.substr(nd.pos, nd.len);
            uint32_t id = (sub.size() == 1)
                              ? static_cast<uint32_t>(single_byte_id[static_cast<uint8_t>(sub[0])])
                              : bpe_table.find(sub);
            out.push_back(static_cast<TokenId>(id));
        }
    }

    // Pre-tokenize a verified-valid-UTF-8 segment using compiled PCRE2 JIT regex, then BPE-encode.
    void encode_ordinary_valid_utf8(std::string_view text, std::vector<TokenId>& out) const {
        if (text.empty()) return;

        // Thread-local match data avoids per-call allocation while staying 100% thread-safe.
        struct MatchDataHolder {
            pcre2_match_data* md = pcre2_match_data_create(16, nullptr);
            ~MatchDataHolder() {
                if (md) pcre2_match_data_free(md);
            }
        };
        thread_local MatchDataHolder tl_md;
        pcre2_match_data* match_data = tl_md.md;

        PCRE2_SPTR subject = reinterpret_cast<PCRE2_SPTR>(text.data());
        const PCRE2_SIZE len = text.size();
        PCRE2_SIZE offset = 0;

        while (offset < len) {
            // Safe to pass PCRE2_NO_UTF_CHECK because caller verified strict UTF-8 validity!
            int rc = jit_available
                         ? pcre2_jit_match(pre_regex, subject, len, offset, PCRE2_NO_UTF_CHECK, match_data, nullptr)
                         : pcre2_match(pre_regex, subject, len, offset, PCRE2_NO_UTF_CHECK, match_data, nullptr);
            if (rc > 0) {
                PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
                PCRE2_SIZE m_start = ovector[0];
                PCRE2_SIZE m_end = ovector[1];
                if (m_start > offset) {
                    bpe_encode_piece(text.substr(offset, m_start - offset), out);
                }
                if (m_end > m_start) {
                    bpe_encode_piece(text.substr(m_start, m_end - m_start), out);
                    offset = m_end;
                } else {
                    out.push_back(single_byte_id[static_cast<uint8_t>(text[offset])]);
                    ++offset;
                }
            } else {
                out.push_back(single_byte_id[static_cast<uint8_t>(text[offset])]);
                ++offset;
            }
        }
    }

    // Pre-tokenize an arbitrary byte segment safely (validates UTF-8 before invoking PCRE2 JIT).
    void encode_ordinary(std::string_view text, std::vector<TokenId>& out) const {
        if (text.empty()) return;
        if (is_valid_utf8(text)) {
            encode_ordinary_valid_utf8(text, out);
            return;
        }
        // Slice around invalid UTF-8 bytes so PCRE2 JIT only ever sees strictly valid UTF-8
        size_t pos = 0;
        size_t valid_start = 0;
        const size_t n = text.size();
        while (pos < n) {
            const int cl = classify_utf8_at(text.data(), n, pos);
            if (cl > 0) {
                pos += static_cast<size_t>(cl);
            } else {
                if (pos > valid_start) {
                    encode_ordinary_valid_utf8(text.substr(valid_start, pos - valid_start), out);
                }
                out.push_back(single_byte_id[static_cast<uint8_t>(text[pos])]);
                ++pos;
                valid_start = pos;
            }
        }
        if (valid_start < n) {
            encode_ordinary_valid_utf8(text.substr(valid_start), out);
        }
    }
};

// -----------------------------------------------------------------------------
// Tokenizer Public Methods
// -----------------------------------------------------------------------------
Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Result<Tokenizer> Tokenizer::load(const std::filesystem::path& model_dir) {
    return load(model_dir / "tiktoken" / "tokenizer.model",
                model_dir / "tokenizer_config.json");
}

Result<Tokenizer> Tokenizer::load(
    const std::filesystem::path& tiktoken_model_path,
    const std::filesystem::path& tokenizer_config_path)
{
    auto impl = std::make_unique<Impl>();

    // 1. Read tiktoken/tokenizer.model
    std::ifstream ifs(tiktoken_model_path, std::ios::binary);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::NotFound,
                          fmt::format("Failed to open tiktoken model: {}", tiktoken_model_path.string()));
    }

    impl->spans.resize(ModelConfig::real_vocab_end);
    std::vector<bool> loaded(ModelConfig::real_vocab_end, false);
    impl->token_arena.reserve(2 * 1024 * 1024);

    std::string line;
    uint32_t loaded_count = 0;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        const size_t sp = line.find(' ');
        if (sp == std::string::npos) {
            return make_error(ErrorCode::InvalidArgument, "Malformed line in tokenizer.model");
        }
        std::string_view b64_sv(line.data(), sp);
        std::string_view rank_sv(line.data() + sp + 1, line.size() - sp - 1);

        unsigned long rank_ul = 0;
        try {
            rank_ul = std::stoul(std::string(rank_sv));
        } catch (...) {
            return make_error(ErrorCode::InvalidArgument, "Invalid rank in tokenizer.model");
        }
        if (rank_ul >= ModelConfig::real_vocab_end) {
            return make_error(ErrorCode::InvalidArgument,
                              fmt::format("Rank {} exceeds unpadded_vocab_size {}",
                                          rank_ul, ModelConfig::real_vocab_end));
        }

        auto raw_res = decode_base64(b64_sv);
        if (!raw_res) return std::unexpected(raw_res.error());
        const std::string& raw = *raw_res;

        const uint32_t id = static_cast<uint32_t>(rank_ul);
        if (loaded[id]) {
            return make_error(ErrorCode::InvalidArgument,
                              fmt::format("Duplicate token ID {} in tokenizer.model", id));
        }
        loaded[id] = true;
        ++loaded_count;

        const uint32_t off = static_cast<uint32_t>(impl->token_arena.size());
        impl->token_arena.append(raw);
        impl->spans[id] = TokenSpan{off, static_cast<uint32_t>(raw.size())};

        if (id < ModelConfig::real_bpe_vocab_size && raw.size() == 1) {
            impl->single_byte_id[static_cast<uint8_t>(raw[0])] = static_cast<TokenId>(id);
        } else if (id >= ModelConfig::special_vocab_start) {
            impl->special_str_to_id[raw] = static_cast<TokenId>(id);
            if (!raw.empty()) {
                impl->special_first_byte[static_cast<uint8_t>(raw[0])] = true;
                impl->max_special_len = std::max(impl->max_special_len, raw.size());
            }
        }
    }

    if (loaded_count != ModelConfig::real_vocab_end) {
        return make_error(ErrorCode::InvalidArgument,
                          fmt::format("Expected {} tokens in tokenizer.model, loaded {}",
                                      ModelConfig::real_vocab_end, loaded_count));
    }

    // Build flat O(1) BPE hash table strictly over [0 .. 199,997]
    impl->bpe_table.build(impl->token_arena, impl->spans, ModelConfig::real_bpe_vocab_size);

    // 2. Load & cross-check tokenizer_config.json via simdjson
    simdjson::dom::parser parser;
    simdjson::padded_string cfg_json;
    if (auto err = simdjson::padded_string::load(tokenizer_config_path.string()).get(cfg_json); err) {
        return make_error(ErrorCode::NotFound,
                          fmt::format("Failed to read {}: {}",
                                      tokenizer_config_path.string(), simdjson::error_message(err)));
    }

    simdjson::dom::element doc;
    if (auto err = parser.parse(cfg_json).get(doc); err) {
        return make_error(ErrorCode::InvalidArgument,
                          fmt::format("Failed to parse tokenizer_config.json: {}",
                                      simdjson::error_message(err)));
    }

    if (uint64_t mml = 0; doc["model_max_length"].get_uint64().get(mml) == simdjson::SUCCESS) {
        impl->max_length = static_cast<uint32_t>(mml);
    }

    // Verify added_tokens_decoder matches [199,998 .. 200,057]
    simdjson::dom::object added_dec;
    if (doc["added_tokens_decoder"].get_object().get(added_dec) == simdjson::SUCCESS) {
        uint32_t special_verified = 0;
        for (auto field : added_dec) {
            unsigned long id_ul = 0;
            try {
                id_ul = std::stoul(std::string(field.key));
            } catch (...) {
                return make_error(ErrorCode::InvalidArgument,
                                  fmt::format("Invalid added_tokens_decoder key '{}'", field.key));
            }
            const uint32_t id = static_cast<uint32_t>(id_ul);
            std::string_view content;
            if (field.value["content"].get_string().get(content) != simdjson::SUCCESS) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Missing content in added_tokens_decoder");
            }
            if (id < ModelConfig::special_vocab_start || id >= ModelConfig::real_vocab_end) {
                return make_error(ErrorCode::InvalidArgument,
                                  fmt::format("Special token ID {} outside [199998, 200058)", id));
            }
            if (impl->token_sv(id) != content) {
                return make_error(ErrorCode::InvalidArgument,
                                  fmt::format("Special token {} mismatch: tiktoken='{}' vs config='{}'",
                                              id, impl->token_sv(id), content));
            }
            ++special_verified;
        }
        if (special_verified != ModelConfig::special_vocab_count) {
            return make_error(ErrorCode::InvalidArgument,
                              fmt::format("Expected {} special tokens in tokenizer_config.json, got {}",
                                          ModelConfig::special_vocab_count, special_verified));
        }
    }

    if (std::string_view eos_str; doc["eos_token"].get_string().get(eos_str) == simdjson::SUCCESS) {
        auto it = impl->special_str_to_id.find(std::string(eos_str));
        if (it == impl->special_str_to_id.end()) {
            return make_error(ErrorCode::InvalidArgument, "eos_token not found in special tokens");
        }
        impl->eos_id = it->second;
    }
    if (std::string_view pad_str; doc["pad_token"].get_string().get(pad_str) == simdjson::SUCCESS) {
        auto it = impl->special_str_to_id.find(std::string(pad_str));
        if (it == impl->special_str_to_id.end()) {
            return make_error(ErrorCode::InvalidArgument, "pad_token not found in special tokens");
        }
        impl->pad_id = it->second;
    }

    // 3. Compile PCRE2-8 pre-tokenization regex with Unicode UCP + JIT
    int errcode = 0;
    PCRE2_SIZE erroffset = 0;
    impl->pre_regex = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(kPreTokenizePattern),
        PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP,
        &errcode,
        &erroffset,
        nullptr);
    if (impl->pre_regex == nullptr) {
        PCRE2_UCHAR errbuf[256];
        pcre2_get_error_message(errcode, errbuf, sizeof(errbuf));
        return make_error(ErrorCode::CompileError,
                          fmt::format("PCRE2 compile failed at offset {}: {}",
                                      erroffset, reinterpret_cast<const char*>(errbuf)));
    }
    impl->jit_available = (pcre2_jit_compile(impl->pre_regex, PCRE2_JIT_COMPLETE) == 0);

    Tokenizer tok;
    tok.impl_ = std::move(impl);
    return tok;
}

Status Tokenizer::verify_against_tokenizer_json(
    const std::filesystem::path& tokenizer_json_path) const
{
    if (!impl_) {
        return make_error(ErrorCode::InvalidArgument, "Tokenizer is not loaded");
    }

    simdjson::padded_string json_buf;
    if (auto err = simdjson::padded_string::load(tokenizer_json_path.string()).get(json_buf); err) {
        return make_error(ErrorCode::NotFound,
                          fmt::format("Failed to load {}: {}",
                                      tokenizer_json_path.string(), simdjson::error_message(err)));
    }

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (auto err = parser.parse(json_buf).get(doc); err) {
        return make_error(ErrorCode::InvalidArgument,
                          fmt::format("Failed to parse tokenizer.json: {}",
                                      simdjson::error_message(err)));
    }

    const auto u2b = build_hf_bytelevel_unicode_to_byte();

    // Verify all 199,998 base BPE vocab entries
    simdjson::dom::object vocab_obj;
    if (auto err = doc["model"]["vocab"].get_object().get(vocab_obj); err) {
        return make_error(ErrorCode::InvalidArgument, "Missing model.vocab in tokenizer.json");
    }

    uint32_t bpe_checked = 0;
    for (auto field : vocab_obj) {
        uint64_t id_u64 = 0;
        if (field.value.get_uint64().get(id_u64) != simdjson::SUCCESS ||
            id_u64 >= ModelConfig::real_bpe_vocab_size) {
            return make_error(ErrorCode::InvalidArgument,
                              fmt::format("Unexpected HF vocab ID {}", id_u64));
        }
        auto raw = decode_hf_bytelevel_str(field.key, u2b);
        if (!raw) return std::unexpected(raw.error());
        if (impl_->token_sv(static_cast<uint32_t>(id_u64)) != *raw) {
            return make_error(ErrorCode::RuntimeError,
                              fmt::format("BPE vocab mismatch at token ID {}", id_u64));
        }
        ++bpe_checked;
    }
    if (bpe_checked != ModelConfig::real_bpe_vocab_size) {
        return make_error(ErrorCode::RuntimeError,
                          fmt::format("HF vocab count {} != expected {}",
                                      bpe_checked, ModelConfig::real_bpe_vocab_size));
    }

    // Verify all 60 added special tokens
    simdjson::dom::array added_arr;
    if (auto err = doc["added_tokens"].get_array().get(added_arr); err) {
        return make_error(ErrorCode::InvalidArgument, "Missing added_tokens in tokenizer.json");
    }
    uint32_t special_checked = 0;
    for (simdjson::dom::element item : added_arr) {
        uint64_t id_u64 = 0;
        std::string_view content;
        if (item["id"].get_uint64().get(id_u64) != simdjson::SUCCESS ||
            item["content"].get_string().get(content) != simdjson::SUCCESS) {
            return make_error(ErrorCode::InvalidArgument, "Malformed added_tokens entry");
        }
        if (id_u64 < ModelConfig::special_vocab_start || id_u64 >= ModelConfig::real_vocab_end) {
            return make_error(ErrorCode::RuntimeError,
                              fmt::format("Added token ID {} outside special range", id_u64));
        }
        if (impl_->token_sv(static_cast<uint32_t>(id_u64)) != content) {
            return make_error(ErrorCode::RuntimeError,
                              fmt::format("Special token mismatch at ID {}", id_u64));
        }
        ++special_checked;
    }
    if (special_checked != ModelConfig::special_vocab_count) {
        return make_error(ErrorCode::RuntimeError,
                          fmt::format("HF added_tokens count {} != expected {}",
                                      special_checked, ModelConfig::special_vocab_count));
    }

    return {};
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, bool allow_special_tokens) const {
    std::vector<TokenId> out;
    if (!impl_ || text.empty()) return out;

    out.reserve(text.size() / 3 + 8);

    if (!allow_special_tokens) {
        impl_->encode_ordinary(text, out);
        return out;
    }

    size_t seg_start = 0;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        const unsigned char ch = static_cast<unsigned char>(text[pos]);
        if (impl_->special_first_byte[ch]) {
            // Fast check: all Inkling special tokens start with "<|" and end with "|>"
            if (ch == '<' && pos + 3 < n && text[pos + 1] == '|') {
                // Bound search strictly to max_special_len so repeated "<|" stays O(N) on 1M prompts!
                const size_t win_len = std::min(n - pos, impl_->max_special_len);
                std::string_view window = text.substr(pos, win_len);
                const size_t rel_close = window.find("|>", 2);
                if (rel_close != std::string_view::npos) {
                    std::string_view cand = window.substr(0, rel_close + 2);
                    auto it = impl_->special_str_to_id.find(std::string(cand));
                    if (it != impl_->special_str_to_id.end()) {
                        if (pos > seg_start) {
                            impl_->encode_ordinary(text.substr(seg_start, pos - seg_start), out);
                        }
                        out.push_back(it->second);
                        pos += rel_close + 2;
                        seg_start = pos;
                        continue;
                    }
                }
            }
        }
        ++pos;
    }

    if (seg_start < n) {
        impl_->encode_ordinary(text.substr(seg_start), out);
    }

    return out;
}

std::string Tokenizer::decode(std::span<const TokenId> tokens, bool skip_special_tokens) const {
    if (!impl_) return {};
    std::string out;
    out.reserve(tokens.size() * 4);
    for (TokenId id : tokens) {
        if (!is_valid_token(id)) continue; // Hard guard: never emit unmapped padding >= 200,058
        if (skip_special_tokens && is_special_token(id)) continue;
        out.append(impl_->token_sv(static_cast<uint32_t>(id)));
    }
    return out;
}

std::string_view Tokenizer::token_bytes(TokenId id) const noexcept {
    if (!impl_ || !is_valid_token(id)) return {};
    return impl_->token_sv(static_cast<uint32_t>(id));
}

std::optional<TokenId> Tokenizer::special_token_id(std::string_view text) const noexcept {
    if (!impl_) return std::nullopt;
    auto it = impl_->special_str_to_id.find(std::string(text));
    if (it == impl_->special_str_to_id.end()) return std::nullopt;
    return it->second;
}

TokenId Tokenizer::eos_token_id() const noexcept {
    return impl_ ? impl_->eos_id : ModelConfig::eos_token_id;
}

TokenId Tokenizer::pad_token_id() const noexcept {
    return impl_ ? impl_->pad_id : ModelConfig::pad_token_id;
}

TokenId Tokenizer::end_message_token_id() const noexcept {
    return impl_ ? impl_->end_message_id : ModelConfig::end_message_token_id;
}

TokenId Tokenizer::image_token_id() const noexcept {
    return impl_ ? impl_->image_id : ModelConfig::image_token_id;
}

uint32_t Tokenizer::model_max_length() const noexcept {
    return impl_ ? impl_->max_length : ModelConfig::max_seq_len;
}

// -----------------------------------------------------------------------------
// Canonical JSON Serializer (compact separators, sorted object keys)
// -----------------------------------------------------------------------------
Result<std::string> Tokenizer::canonicalize_json(std::string_view json_text) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json_text.data(), json_text.size());
    simdjson::dom::element elem;
    if (auto err = parser.parse(padded).get(elem); err) {
        return make_error(ErrorCode::InvalidArgument,
                          fmt::format("Invalid JSON: {}", simdjson::error_message(err)));
    }
    std::string out;
    out.reserve(json_text.size());
    serialize_simdjson_canonical(out, elem);
    return out;
}

// -----------------------------------------------------------------------------
// Chat Template Renderer (verbatim match to model/chat_template.jinja)
// -----------------------------------------------------------------------------
Result<std::string> Tokenizer::render_chat_template(
    std::span<const ChatMessage> messages,
    const ChatTemplateOptions& opts) const
{
    static const std::unordered_map<std::string_view, double> kEffortMap = {
        {"none", 0.0},
        {"minimal", 0.1},
        {"low", 0.2},
        {"medium", 0.7},
        {"high", 0.9},
        {"xhigh", 0.99},
        {"max", 0.99},
    };
    static const std::unordered_map<std::string_view, std::string_view> kRoleToken = {
        {"user", "<|message_user|>"},
        {"assistant", "<|message_model|>"},
        {"system", "<|message_system|>"},
        {"tool", "<|message_tool|>"},
    };

    // Resolve reasoning effort once
    double effort_num = 0.9;
    if (opts.reasoning_effort_value.has_value()) {
        effort_num = *opts.reasoning_effort_value;
    } else if (opts.reasoning_effort_name.has_value()) {
        std::string key = trim_ascii(*opts.reasoning_effort_name);
        auto it = kEffortMap.find(key);
        if (it != kEffortMap.end()) {
            effort_num = it->second;
        } else {
            // Allow numeric string fallback
            try {
                size_t consumed = 0;
                double parsed = std::stod(key, &consumed);
                if (consumed != key.size()) {
                    return make_error(ErrorCode::InvalidArgument,
                                      fmt::format("Unknown reasoning_effort: {}", *opts.reasoning_effort_name));
                }
                effort_num = parsed;
            } catch (...) {
                return make_error(ErrorCode::InvalidArgument,
                                  fmt::format("Unknown reasoning_effort: {}", *opts.reasoning_effort_name));
            }
        }
    }
    if (std::isnan(effort_num) || effort_num < 0.0 || effort_num > 0.99) {
        return make_error(ErrorCode::InvalidArgument, "reasoning_effort must be in [0.0, 0.99]");
    }

    auto emit_thinking_effort = [&](std::string& dst) {
        dst.append("<|message_system|><|content_text|>Thinking effort level: ");
        if (effort_num == 0.0) {
            dst.push_back('0');
        } else {
            dst.append(fmt::format("{}", effort_num));
        }
        dst.append("<|end_message|>");
    };

    std::string out;
    out.reserve(512);

    // 1. Optional tool declarations block
    if (!opts.tools.empty()) {
        out.append("<|message_system|>tool_declare<|content_xml|>[");
        for (size_t i = 0; i < opts.tools.size(); ++i) {
            if (i > 0) out.push_back(',');
            const ToolDefinition& tool = opts.tools[i];
            std::string params_canon = "{}";
            if (!tool.parameters_json.empty()) {
                auto canon_res = canonicalize_json(tool.parameters_json);
                if (!canon_res) return std::unexpected(canon_res.error());
                params_canon = std::move(*canon_res);
            }
            // Keys strictly sorted: description, name, parameters, type
            out.append("{\"description\":");
            append_json_string(out, tool.description);
            out.append(",\"name\":");
            append_json_string(out, tool.name);
            out.append(",\"parameters\":");
            out.append(params_canon);
            out.append(",\"type\":");
            append_json_string(out, tool.type.empty() ? std::string_view("function")
                                                      : std::string_view(tool.type));
            out.push_back('}');
        }
        out.append("]<|end_message|>");
    }

    // 2. Render each message in turn
    bool effort_emitted = false;
    for (const ChatMessage& msg : messages) {
        auto role_it = kRoleToken.find(msg.role);
        if (role_it == kRoleToken.end()) {
            return make_error(ErrorCode::InvalidArgument,
                              fmt::format("Unknown message role: {}", msg.role));
        }

        if (!effort_emitted && msg.role != "system") {
            emit_thinking_effort(out);
            effort_emitted = true;
        }

        std::string header(role_it->second);
        if (msg.role == "tool") {
            if (msg.name.has_value() && !msg.name->empty()) {
                header.append(*msg.name);
            } else if (msg.tool_call_id.has_value() && !msg.tool_call_id->empty()) {
                for (const ChatMessage& prev : messages) {
                    if (prev.role == "assistant") {
                        for (const ToolCall& tc : prev.tool_calls) {
                            if (tc.id == *msg.tool_call_id && !tc.name.empty()) {
                                header.append(tc.name);
                            }
                        }
                    }
                }
            }
        } else if (msg.role == "assistant" && msg.name.has_value() && !msg.name->empty()) {
            header.append(*msg.name);
        }

        // Optional assistant reasoning block
        if (msg.role == "assistant" && msg.reasoning_content.has_value() &&
            !msg.reasoning_content->empty()) {
            out.append(header);
            out.append("<|content_thinking|>");
            out.append(*msg.reasoning_content);
            out.append("<|end_message|>");
        }

        // Content string or multi-part array
        if (msg.parts.empty()) {
            const bool suppress_empty =
                (msg.role == "assistant") &&
                (!msg.tool_calls.empty() ||
                 (msg.reasoning_content.has_value() && !msg.reasoning_content->empty()));
            if (!msg.content.empty() || !suppress_empty) {
                out.append(header);
                out.append("<|content_text|>");
                out.append(msg.content);
                out.append("<|end_message|>");
            }
        } else {
            for (const ContentPart& part : msg.parts) {
                if (part.type == ContentPart::Type::Text) {
                    out.append(header);
                    out.append("<|content_text|>");
                    out.append(part.text);
                    out.append("<|end_message|>");
                } else if (part.type == ContentPart::Type::Image) {
                    if (msg.role != "user" && msg.role != "tool") {
                        return make_error(ErrorCode::InvalidArgument,
                                          "Image content is only supported for user and tool messages");
                    }
                    out.append(header);
                    out.append("<|content_image|><|unused_200054|><|end_message|>");
                }
            }
        }

        // Assistant tool calls
        if (msg.role == "assistant" && !msg.tool_calls.empty()) {
            for (const ToolCall& tc : msg.tool_calls) {
                if (tc.name.empty()) {
                    return make_error(ErrorCode::InvalidArgument,
                                      "tool call function name must be non-empty");
                }
                if (msg.name.has_value() && !msg.name->empty() && *msg.name != tc.name) {
                    return make_error(ErrorCode::InvalidArgument,
                                      fmt::format("assistant name {} does not match tool call {}",
                                                  *msg.name, tc.name));
                }

                // Parse and verify arguments is a JSON object, then canonicalize with sorted keys
                std::string args_src = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
                simdjson::dom::parser arg_parser;
                simdjson::padded_string padded(args_src.data(), args_src.size());
                simdjson::dom::element arg_elem;
                if (auto err = arg_parser.parse(padded).get(arg_elem); err) {
                    return make_error(ErrorCode::InvalidArgument,
                                      fmt::format("Invalid tool call arguments JSON: {}",
                                                  simdjson::error_message(err)));
                }
                if (arg_elem.type() != simdjson::dom::element_type::OBJECT) {
                    return make_error(ErrorCode::InvalidArgument,
                                      "tool call arguments must be a JSON object");
                }
                std::string args_canon;
                serialize_simdjson_canonical(args_canon, arg_elem);

                out.append("<|message_model|>");
                out.append(tc.name);
                out.append("<|content_invoke_tool_json|>{\"name\":");
                append_json_string(out, tc.name);
                out.append(",\"args\":");
                out.append(args_canon);
                out.append("}<|end_message|>");
            }
        }

        if (msg.role == "assistant") {
            out.append("<|content_model_end_sampling|>");
        }
    }

    if (!effort_emitted) {
        emit_thinking_effort(out);
    }

    return out;
}

// -----------------------------------------------------------------------------
// Response Parser (matching tokenizer_config.json response_template)
// -----------------------------------------------------------------------------
ParsedAssistantResponse Tokenizer::parse_assistant_response(std::string_view raw_text) {
    ParsedAssistantResponse res;

    // Truncate at <|content_model_end_sampling|> if present
    if (size_t eos_pos = raw_text.find("<|content_model_end_sampling|>");
        eos_pos != std::string_view::npos) {
        raw_text = raw_text.substr(0, eos_pos);
    }

    static constexpr std::array<std::pair<std::string_view, int>, 5> kChannelTags = {{
        {"<|content_thinking|>", 0},
        {"<|content_text|>", 1},
        {"<|content_tool_error|>", 1},
        {"<|content_invoke_tool_text|>", 1},
        {"<|content_invoke_tool_json|>", 2},
    }};

    size_t pos = 0;
    uint32_t call_idx = 0;
    bool found_any_channel = false;

    while (pos < raw_text.size()) {
        size_t best_pos = std::string_view::npos;
        size_t best_len = 0;
        int best_kind = -1;
        for (const auto& [tag, kind] : kChannelTags) {
            size_t p = raw_text.find(tag, pos);
            if (p != std::string_view::npos && p < best_pos) {
                best_pos = p;
                best_len = tag.size();
                best_kind = kind;
            }
        }
        if (best_pos == std::string_view::npos) {
            break;
        }
        found_any_channel = true;
        const size_t body_start = best_pos + best_len;
        size_t body_end = raw_text.find("<|end_message|>", body_start);
        const bool has_close = (body_end != std::string_view::npos);
        if (!has_close) {
            body_end = raw_text.size();
        }
        std::string_view body = raw_text.substr(body_start, body_end - body_start);

        if (best_kind == 0) {
            res.reasoning_content.append(body);
        } else if (best_kind == 1) {
            res.content.append(body);
        } else if (best_kind == 2) {
            simdjson::dom::parser parser;
            simdjson::padded_string padded(body.data(), body.size());
            simdjson::dom::element elem;
            if (parser.parse(padded).get(elem) == simdjson::SUCCESS &&
                elem.type() == simdjson::dom::element_type::OBJECT) {
                ToolCall tc;
                tc.id = fmt::format("call_{}", ++call_idx);
                if (std::string_view fn_name;
                    elem["name"].get_string().get(fn_name) == simdjson::SUCCESS) {
                    tc.name = std::string(fn_name);
                }
                simdjson::dom::element args_elem;
                if (elem["args"].get(args_elem) == simdjson::SUCCESS) {
                    serialize_simdjson_canonical(tc.arguments_json, args_elem);
                } else {
                    tc.arguments_json = "{}";
                }
                res.tool_calls.push_back(std::move(tc));
            }
        }

        pos = has_close ? (body_end + std::string_view("<|end_message|>").size()) : raw_text.size();
    }

    // If the raw response had no Inkling special tags (e.g., JSON-only constrained output),
    // treat the entire string as assistant content.
    if (!found_any_channel && !raw_text.empty()) {
        res.content = std::string(raw_text);
    }

    return res;
}

// -----------------------------------------------------------------------------
// Top-32k Remap Table Builder (128 KB LUT + 201,088-bit Bitmap)
// -----------------------------------------------------------------------------
Top32kTable Tokenizer::build_top32k_table(
    std::span<const uint64_t> token_frequencies,
    bool pin_all_single_bytes) const
{
    Top32kTable tbl;
    tbl.full_to_compact.assign(ModelConfig::real_vocab_end, -1);
    tbl.bitmap.assign(Top32kTable::kBitmaskWords, 0ULL);

    if (!impl_) return tbl;

    uint32_t next_slot = 0;
    auto pin = [&](TokenId id) {
        if (!is_valid_token(id)) return;
        if (next_slot >= Top32kTable::kSize) return;
        if (tbl.full_to_compact[static_cast<size_t>(id)] >= 0) return;
        tbl.compact_to_full[next_slot] = static_cast<uint32_t>(id);
        tbl.full_to_compact[static_cast<size_t>(id)] = static_cast<int32_t>(next_slot);
        tbl.bitmap[static_cast<size_t>(id) >> 6] |= (1ULL << (static_cast<uint32_t>(id) & 63u));
        ++next_slot;
    };

    // Priority 1: Pin ALL 60 special/tool/image tokens [199,998 .. 200,057] (Ground Truth D1!)
    for (uint32_t id = ModelConfig::special_vocab_start; id < ModelConfig::real_vocab_end; ++id) {
        pin(static_cast<TokenId>(id));
    }

    // Priority 2: Pin ASCII JSON structural delimiters, digits, whitespace & keywords
    static constexpr std::string_view kJsonDelimiterBytes = "{}[]:,\"\\-.0123456789 \t\n\r+eE";
    for (unsigned char c : kJsonDelimiterBytes) {
        pin(impl_->single_byte_id[c]);
    }
    static constexpr std::array<std::string_view, 28> kJsonMultiTokens = {
        "true", "false", "null", " true", " false", " null",
        "\":", "\": ", "\",", "\":\"", "{\"", "\"}", "[\"", "\"]",
        "},", "],", "}}", "]]", "]}", "}]",
        "\n  ", "\n    ", "\n      ", "\n        ",
        "  ", "    ", ", ", ": ",
    };
    for (std::string_view tok_sv : kJsonMultiTokens) {
        if (uint32_t id = impl_->bpe_table.find(tok_sv); id != kInvalidRank) {
            pin(static_cast<TokenId>(id));
        }
    }

    // Priority 3: Optionally pin all 256 single-byte BPE tokens [0..255]
    if (pin_all_single_bytes) {
        for (int b = 0; b < 256; ++b) {
            pin(impl_->single_byte_id[static_cast<size_t>(b)]);
        }
    }

    // Priority 4: Fill remaining slots up to 32,768 using empirical frequency table
    // or ascending BPE rank (lowest rank = highest training frequency).
    if (token_frequencies.size() >= ModelConfig::real_bpe_vocab_size) {
        std::vector<uint32_t> order(ModelConfig::real_bpe_vocab_size);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return token_frequencies[a] > token_frequencies[b];
        });
        for (uint32_t id : order) {
            if (next_slot >= Top32kTable::kSize) break;
            pin(static_cast<TokenId>(id));
        }
    } else {
        for (uint32_t id = 0; id < ModelConfig::real_bpe_vocab_size && next_slot < Top32kTable::kSize; ++id) {
            pin(static_cast<TokenId>(id));
        }
    }

    // Hard invariant: clear padding bits >= 200,058
    constexpr size_t kLastWord = ModelConfig::real_vocab_end / 64;
    constexpr uint64_t kLastMask = (1ULL << (ModelConfig::real_vocab_end % 64)) - 1ULL;
    tbl.bitmap[kLastWord] &= kLastMask;
    for (size_t w = kLastWord + 1; w < Top32kTable::kBitmaskWords; ++w) {
        tbl.bitmap[w] = 0ULL;
    }

    return tbl;
}

} // namespace octoling
