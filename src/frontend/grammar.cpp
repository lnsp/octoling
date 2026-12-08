#include "octoling/grammar.hpp"

#include <fmt/format.h>
#include <simdjson.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>
#include <utility>

namespace octoling {

namespace {

inline constexpr int32_t kDeadState = -1;
inline constexpr uint32_t kMaxDfaStates = 4096;
inline constexpr uint32_t kMaxPdaDepth = 64;
inline constexpr uint32_t kMaxActiveBranches = 32;
inline constexpr uint32_t kNoNode = std::numeric_limits<uint32_t>::max();

[[nodiscard]] inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

[[nodiscard]] inline bool is_hex_digit(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline void set_bit(std::span<uint64_t> mask, uint32_t id) noexcept {
    mask[id >> 6] |= (1ULL << (id & 63u));
}

inline void or_mask(std::span<uint64_t> dst, const std::array<uint64_t, kGrammarBitmaskWords>& src) noexcept {
    for (size_t i = 0; i < kGrammarBitmaskWords; ++i) {
        dst[i] |= src[i];
    }
}

inline void hard_zero_padding(std::span<uint64_t> mask) noexcept {
    mask[kGrammarLastValidWord] &= kGrammarLastValidMask;
    for (size_t i = kGrammarLastValidWord + 1; i < kGrammarBitmaskWords; ++i) {
        mask[i] = 0ULL;
    }
}

// 256-bit byte set helper
struct ByteSet {
    std::array<uint64_t, 4> bits{};

    constexpr void set(uint8_t b) noexcept { bits[b >> 6] |= (1ULL << (b & 63u)); }
    constexpr void clear(uint8_t b) noexcept { bits[b >> 6] &= ~(1ULL << (b & 63u)); }
    [[nodiscard]] constexpr bool test(uint8_t b) const noexcept {
        return (bits[b >> 6] & (1ULL << (b & 63u))) != 0;
    }
    constexpr void merge(const ByteSet& o) noexcept {
        for (size_t i = 0; i < 4; ++i) bits[i] |= o.bits[i];
    }
    constexpr void invert() noexcept {
        for (size_t i = 0; i < 4; ++i) bits[i] = ~bits[i];
    }
    [[nodiscard]] constexpr bool empty() const noexcept {
        return (bits[0] | bits[1] | bits[2] | bits[3]) == 0;
    }
};

// Advance UTF-8 continuation state for one byte. Returns false if invalid UTF-8 byte sequence.
[[nodiscard]] inline bool advance_utf8_byte(uint8_t b, uint8_t& rem) noexcept {
    if (rem == 0) {
        if (b < 0x80u) {
            return true;
        }
        if (b >= 0xC2u && b <= 0xDFu) {
            rem = 1;
            return true;
        }
        if (b >= 0xE0u && b <= 0xEFu) {
            rem = 2;
            return true;
        }
        if (b >= 0xF0u && b <= 0xF4u) {
            rem = 3;
            return true;
        }
        return false;
    }
    if ((b & 0xC0u) == 0x80u) {
        --rem;
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Byte-Level Regex -> Thompson NFA -> Subset-Construction DFA Compiler
// -----------------------------------------------------------------------------
struct ByteDfa {
    std::vector<std::array<int32_t, 256>> trans;
    std::vector<uint8_t> accepting;
    std::vector<ByteSet> allowed_bytes;
    std::vector<uint8_t> safe_str_self_loop; // 1 if all JSON-string-safe bytes self-loop at state q

    [[nodiscard]] int32_t step(int32_t q, uint8_t b) const noexcept {
        if (q < 0 || static_cast<size_t>(q) >= trans.size()) return kDeadState;
        return trans[static_cast<size_t>(q)][b];
    }

    [[nodiscard]] bool is_accepting(int32_t q) const noexcept {
        return q >= 0 && static_cast<size_t>(q) < accepting.size() &&
               accepting[static_cast<size_t>(q)] != 0;
    }

    void finalize_metadata() {
        const size_t n = trans.size();
        allowed_bytes.resize(n);
        safe_str_self_loop.assign(n, 0);
        for (size_t q = 0; q < n; ++q) {
            ByteSet bs;
            bool all_safe_loop = true;
            for (int b = 0; b < 256; ++b) {
                const int32_t nxt = trans[q][static_cast<size_t>(b)];
                if (nxt != kDeadState) {
                    bs.set(static_cast<uint8_t>(b));
                }
                const bool is_safe_str_byte =
                    (b >= 0x20 && b != '"' && b != '\\' && b < 0x80) || (b >= 0x80);
                if (is_safe_str_byte && nxt != static_cast<int32_t>(q)) {
                    all_safe_loop = false;
                }
            }
            allowed_bytes[q] = bs;
            safe_str_self_loop[q] = all_safe_loop ? 1 : 0;
        }
    }
};

struct NfaState {
    bool has_char = false;
    ByteSet match_bytes;
    int32_t out1 = kDeadState;
    int32_t out2 = kDeadState; // epsilon split if !has_char
};

struct NfaFrag {
    int32_t start = kDeadState;
    int32_t end = kDeadState;
};

class RegexCompiler {
public:
    explicit RegexCompiler(std::string_view pattern) : pat_(pattern) {}

    [[nodiscard]] Result<ByteDfa> compile() {
        // Strip outer ^ / $ anchors if present (matching is full-sequence)
        if (!pat_.empty() && pat_.front() == '^') pat_.remove_prefix(1);
        if (!pat_.empty() && pat_.back() == '$' &&
            (pat_.size() < 2 || pat_[pat_.size() - 2] != '\\')) {
            pat_.remove_suffix(1);
        }

        auto frag_res = parse_alt();
        if (!frag_res) return std::unexpected(frag_res.error());
        if (pos_ != pat_.size()) {
            return make_error(ErrorCode::CompileError,
                              fmt::format("Unexpected regex character '{}' at offset {}",
                                          pat_[pos_], pos_));
        }
        return determinize(*frag_res);
    }

private:
    std::string_view pat_;
    size_t pos_ = 0;
    std::vector<NfaState> nfa_;

    int32_t new_state() {
        int32_t id = static_cast<int32_t>(nfa_.size());
        nfa_.push_back(NfaState{});
        return id;
    }

    NfaFrag make_epsilon() {
        int32_t s = new_state();
        int32_t e = new_state();
        nfa_[static_cast<size_t>(s)].out1 = e;
        return {s, e};
    }

    NfaFrag make_bytes(const ByteSet& bs) {
        int32_t s = new_state();
        int32_t e = new_state();
        nfa_[static_cast<size_t>(s)].has_char = true;
        nfa_[static_cast<size_t>(s)].match_bytes = bs;
        nfa_[static_cast<size_t>(s)].out1 = e;
        return {s, e};
    }

    NfaFrag clone_frag(NfaFrag f) {
        // BFS clone reachable states from f.start up to f.end
        std::unordered_map<int32_t, int32_t> remap;
        std::queue<int32_t> q;
        remap[f.start] = new_state();
        q.push(f.start);
        while (!q.empty()) {
            int32_t u = q.front();
            q.pop();
            int32_t nu = remap[u];
            NfaState st = nfa_[static_cast<size_t>(u)];
            nfa_[static_cast<size_t>(nu)].has_char = st.has_char;
            nfa_[static_cast<size_t>(nu)].match_bytes = st.match_bytes;
            auto map_edge = [&](int32_t v) -> int32_t {
                if (v == kDeadState) return kDeadState;
                auto it = remap.find(v);
                if (it == remap.end()) {
                    int32_t nv = new_state();
                    remap[v] = nv;
                    q.push(v);
                    return nv;
                }
                return it->second;
            };
            nfa_[static_cast<size_t>(nu)].out1 = map_edge(st.out1);
            nfa_[static_cast<size_t>(nu)].out2 = map_edge(st.out2);
        }
        return {remap[f.start], remap[f.end]};
    }

    NfaFrag concat(NfaFrag a, NfaFrag b) {
        nfa_[static_cast<size_t>(a.end)].out1 = b.start;
        return {a.start, b.end};
    }

    NfaFrag alternate(NfaFrag a, NfaFrag b) {
        int32_t s = new_state();
        int32_t e = new_state();
        nfa_[static_cast<size_t>(s)].out1 = a.start;
        nfa_[static_cast<size_t>(s)].out2 = b.start;
        nfa_[static_cast<size_t>(a.end)].out1 = e;
        nfa_[static_cast<size_t>(b.end)].out1 = e;
        return {s, e};
    }

    NfaFrag zero_or_more(NfaFrag a) {
        int32_t s = new_state();
        int32_t e = new_state();
        nfa_[static_cast<size_t>(s)].out1 = a.start;
        nfa_[static_cast<size_t>(s)].out2 = e;
        nfa_[static_cast<size_t>(a.end)].out1 = a.start;
        nfa_[static_cast<size_t>(a.end)].out2 = e;
        return {s, e};
    }

    NfaFrag one_or_more(NfaFrag a) {
        int32_t s = new_state();
        int32_t e = new_state();
        nfa_[static_cast<size_t>(s)].out1 = a.start;
        nfa_[static_cast<size_t>(a.end)].out1 = a.start;
        nfa_[static_cast<size_t>(a.end)].out2 = e;
        return {s, e};
    }

    NfaFrag optional(NfaFrag a) {
        int32_t s = new_state();
        int32_t e = new_state();
        nfa_[static_cast<size_t>(s)].out1 = a.start;
        nfa_[static_cast<size_t>(s)].out2 = e;
        nfa_[static_cast<size_t>(a.end)].out1 = e;
        return {s, e};
    }

    static void add_shorthand(ByteSet& bs, char c) {
        auto add_range = [&](int lo, int hi) {
            for (int i = lo; i <= hi; ++i) bs.set(static_cast<uint8_t>(i));
        };
        switch (c) {
            case 'd': add_range('0', '9'); break;
            case 'D': {
                ByteSet tmp;
                for (int i = '0'; i <= '9'; ++i) tmp.set(static_cast<uint8_t>(i));
                tmp.invert();
                bs.merge(tmp);
                break;
            }
            case 'w':
                add_range('a', 'z');
                add_range('A', 'Z');
                add_range('0', '9');
                bs.set('_');
                break;
            case 'W': {
                ByteSet tmp;
                add_shorthand(tmp, 'w');
                tmp.invert();
                bs.merge(tmp);
                break;
            }
            case 's':
                bs.set(' ');
                bs.set('\t');
                bs.set('\n');
                bs.set('\r');
                bs.set('\f');
                bs.set('\v');
                break;
            case 'S': {
                ByteSet tmp;
                add_shorthand(tmp, 's');
                tmp.invert();
                bs.merge(tmp);
                break;
            }
            default: break;
        }
    }

    Result<ByteSet> parse_escape_class() {
        if (pos_ >= pat_.size()) {
            return make_error(ErrorCode::CompileError, "Trailing backslash in regex");
        }
        char c = pat_[pos_++];
        ByteSet bs;
        switch (c) {
            case 'd': case 'D': case 'w': case 'W': case 's': case 'S':
                add_shorthand(bs, c);
                return bs;
            case 'n': bs.set('\n'); return bs;
            case 'r': bs.set('\r'); return bs;
            case 't': bs.set('\t'); return bs;
            case 'f': bs.set('\f'); return bs;
            case 'v': bs.set('\v'); return bs;
            case 'x': {
                if (pos_ + 2 > pat_.size() || !is_hex_digit(static_cast<uint8_t>(pat_[pos_])) ||
                    !is_hex_digit(static_cast<uint8_t>(pat_[pos_ + 1]))) {
                    return make_error(ErrorCode::CompileError, "Invalid \\xHH escape in regex");
                }
                auto hv = [](char ch) -> uint8_t {
                    if (ch >= '0' && ch <= '9') return static_cast<uint8_t>(ch - '0');
                    if (ch >= 'a' && ch <= 'f') return static_cast<uint8_t>(10 + ch - 'a');
                    return static_cast<uint8_t>(10 + ch - 'A');
                };
                uint8_t byte_val = static_cast<uint8_t>((hv(pat_[pos_]) << 4) | hv(pat_[pos_ + 1]));
                pos_ += 2;
                bs.set(byte_val);
                return bs;
            }
            default:
                bs.set(static_cast<uint8_t>(c));
                return bs;
        }
    }

    Result<NfaFrag> parse_char_class() {
        // '[' already consumed
        bool negate = false;
        if (pos_ < pat_.size() && pat_[pos_] == '^') {
            negate = true;
            ++pos_;
        }
        ByteSet bs;
        bool first = true;
        while (pos_ < pat_.size()) {
            char c = pat_[pos_];
            if (c == ']' && !first) {
                ++pos_;
                if (negate) bs.invert();
                return make_bytes(bs);
            }
            first = false;

            if (c == '\\') {
                ++pos_;
                auto esc = parse_escape_class();
                if (!esc) return std::unexpected(esc.error());
                bs.merge(*esc);
            } else {
                uint8_t lo = static_cast<uint8_t>(pat_[pos_++]);
                if (pos_ + 1 < pat_.size() && pat_[pos_] == '-' && pat_[pos_ + 1] != ']') {
                    ++pos_; // consume '-'
                    uint8_t hi = 0;
                    if (pat_[pos_] == '\\') {
                        ++pos_;
                        auto esc = parse_escape_class();
                        if (!esc) return std::unexpected(esc.error());
                        // Extract single byte for range end
                        for (int b = 0; b < 256; ++b) {
                            if (esc->test(static_cast<uint8_t>(b))) {
                                hi = static_cast<uint8_t>(b);
                                break;
                            }
                        }
                    } else {
                        hi = static_cast<uint8_t>(pat_[pos_++]);
                    }
                    if (lo > hi) {
                        return make_error(ErrorCode::CompileError, "Reversed character range in regex");
                    }
                    for (int b = lo; b <= hi; ++b) bs.set(static_cast<uint8_t>(b));
                } else {
                    bs.set(lo);
                }
            }
        }
        return make_error(ErrorCode::CompileError, "Unterminated '[' character class in regex");
    }

    Result<NfaFrag> parse_atom() {
        if (pos_ >= pat_.size()) return make_epsilon();
        char c = pat_[pos_];
        if (c == '(') {
            ++pos_;
            if (pos_ + 1 < pat_.size() && pat_[pos_] == '?' && pat_[pos_ + 1] == ':') {
                pos_ += 2; // non-capturing group
            }
            auto inner = parse_alt();
            if (!inner) return std::unexpected(inner.error());
            if (pos_ >= pat_.size() || pat_[pos_] != ')') {
                return make_error(ErrorCode::CompileError, "Missing closing ')' in regex");
            }
            ++pos_;
            return inner;
        }
        if (c == '[') {
            ++pos_;
            return parse_char_class();
        }
        if (c == '.') {
            ++pos_;
            ByteSet bs;
            bs.invert();
            bs.clear('\n');
            bs.clear('\r');
            return make_bytes(bs);
        }
        if (c == '\\') {
            ++pos_;
            auto esc = parse_escape_class();
            if (!esc) return std::unexpected(esc.error());
            return make_bytes(*esc);
        }
        if (c == '^' || c == '$') {
            ++pos_;
            return make_epsilon();
        }
        ++pos_;
        ByteSet bs;
        bs.set(static_cast<uint8_t>(c));
        return make_bytes(bs);
    }

    Result<NfaFrag> parse_quantified() {
        auto atom_res = parse_atom();
        if (!atom_res) return std::unexpected(atom_res.error());
        NfaFrag f = *atom_res;

        while (pos_ < pat_.size()) {
            char q = pat_[pos_];
            if (q == '*') {
                ++pos_;
                f = zero_or_more(f);
            } else if (q == '+') {
                ++pos_;
                f = one_or_more(f);
            } else if (q == '?') {
                ++pos_;
                f = optional(f);
            } else if (q == '{') {
                size_t save = pos_;
                ++pos_;
                auto parse_num = [&]() -> std::optional<uint32_t> {
                    if (pos_ >= pat_.size() || pat_[pos_] < '0' || pat_[pos_] > '9') return std::nullopt;
                    uint32_t v = 0;
                    while (pos_ < pat_.size() && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
                        v = v * 10 + static_cast<uint32_t>(pat_[pos_++] - '0');
                        if (v > 256) return std::nullopt;
                    }
                    return v;
                };
                auto min_v = parse_num();
                if (!min_v.has_value()) {
                    pos_ = save;
                    break;
                }
                bool unbounded = false;
                uint32_t max_v = *min_v;
                if (pos_ < pat_.size() && pat_[pos_] == ',') {
                    ++pos_;
                    if (pos_ < pat_.size() && pat_[pos_] == '}') {
                        unbounded = true;
                    } else {
                        auto mv = parse_num();
                        if (!mv.has_value()) {
                            return make_error(ErrorCode::CompileError, "Invalid {m,n} quantifier in regex");
                        }
                        max_v = *mv;
                    }
                }
                if (pos_ >= pat_.size() || pat_[pos_] != '}') {
                    return make_error(ErrorCode::CompileError, "Unterminated {m,n} quantifier in regex");
                }
                ++pos_;
                if (!unbounded && max_v < *min_v) {
                    return make_error(ErrorCode::CompileError, "Invalid {m,n} range with m > n");
                }

                NfaFrag orig = f;
                NfaFrag acc = make_epsilon();
                for (uint32_t i = 0; i < *min_v; ++i) {
                    acc = concat(acc, clone_frag(orig));
                }
                if (unbounded) {
                    acc = concat(acc, zero_or_more(clone_frag(orig)));
                } else {
                    for (uint32_t i = *min_v; i < max_v; ++i) {
                        acc = concat(acc, optional(clone_frag(orig)));
                    }
                }
                f = acc;
            } else {
                break;
            }
            // Allow lazy '?' suffix after quantifier (same language for DFA matching)
            if (pos_ < pat_.size() && pat_[pos_] == '?') {
                ++pos_;
            }
        }
        return f;
    }

    Result<NfaFrag> parse_seq() {
        NfaFrag acc = make_epsilon();
        bool has_any = false;
        while (pos_ < pat_.size() && pat_[pos_] != '|' && pat_[pos_] != ')') {
            auto part = parse_quantified();
            if (!part) return std::unexpected(part.error());
            acc = has_any ? concat(acc, *part) : *part;
            has_any = true;
        }
        return acc;
    }

    Result<NfaFrag> parse_alt() {
        auto lhs = parse_seq();
        if (!lhs) return std::unexpected(lhs.error());
        NfaFrag acc = *lhs;
        while (pos_ < pat_.size() && pat_[pos_] == '|') {
            ++pos_;
            auto rhs = parse_seq();
            if (!rhs) return std::unexpected(rhs.error());
            acc = alternate(acc, *rhs);
        }
        return acc;
    }

    Result<ByteDfa> determinize(NfaFrag frag) {
        auto eps_closure = [&](const std::vector<int32_t>& seeds) {
            std::vector<uint8_t> vis(nfa_.size(), 0);
            std::vector<int32_t> stack = seeds;
            std::vector<int32_t> res;
            for (int32_t s : seeds) {
                if (s >= 0 && !vis[static_cast<size_t>(s)]) {
                    vis[static_cast<size_t>(s)] = 1;
                    res.push_back(s);
                }
            }
            while (!stack.empty()) {
                int32_t u = stack.back();
                stack.pop_back();
                const NfaState& st = nfa_[static_cast<size_t>(u)];
                if (!st.has_char) {
                    for (int32_t v : {st.out1, st.out2}) {
                        if (v >= 0 && !vis[static_cast<size_t>(v)]) {
                            vis[static_cast<size_t>(v)] = 1;
                            res.push_back(v);
                            stack.push_back(v);
                        }
                    }
                }
            }
            std::sort(res.begin(), res.end());
            return res;
        };

        ByteDfa dfa;
        std::map<std::vector<int32_t>, int32_t> state_map;
        std::queue<std::vector<int32_t>> work;

        auto init = eps_closure({frag.start});
        state_map[init] = 0;
        dfa.trans.emplace_back();
        dfa.trans.back().fill(kDeadState);
        dfa.accepting.push_back(
            std::binary_search(init.begin(), init.end(), frag.end) ? 1 : 0);
        work.push(std::move(init));

        while (!work.empty()) {
            auto cur = std::move(work.front());
            work.pop();
            const int32_t cur_id = state_map[cur];

            // Collect which bytes have outgoing transitions from cur
            ByteSet active;
            for (int32_t u : cur) {
                if (nfa_[static_cast<size_t>(u)].has_char) {
                    active.merge(nfa_[static_cast<size_t>(u)].match_bytes);
                }
            }
            if (active.empty()) continue;

            for (int b = 0; b < 256; ++b) {
                if (!active.test(static_cast<uint8_t>(b))) continue;
                std::vector<int32_t> moved;
                for (int32_t u : cur) {
                    const NfaState& st = nfa_[static_cast<size_t>(u)];
                    if (st.has_char && st.match_bytes.test(static_cast<uint8_t>(b)) &&
                        st.out1 >= 0) {
                        moved.push_back(st.out1);
                    }
                }
                if (moved.empty()) continue;
                auto next_set = eps_closure(moved);
                auto it = state_map.find(next_set);
                int32_t next_id = kDeadState;
                if (it == state_map.end()) {
                    if (dfa.trans.size() >= kMaxDfaStates) {
                        return make_error(ErrorCode::CompileError,
                                          "Regex DFA exceeded state limit (4096)");
                    }
                    next_id = static_cast<int32_t>(dfa.trans.size());
                    state_map[next_set] = next_id;
                    dfa.trans.emplace_back();
                    dfa.trans.back().fill(kDeadState);
                    dfa.accepting.push_back(
                        std::binary_search(next_set.begin(), next_set.end(), frag.end) ? 1 : 0);
                    work.push(std::move(next_set));
                } else {
                    next_id = it->second;
                }
                dfa.trans[static_cast<size_t>(cur_id)][static_cast<size_t>(b)] = next_id;
            }
        }

        dfa.finalize_metadata();
        return dfa;
    }
};

// Compile an exact set of byte strings (e.g., JSON enum literals) into a deterministic trie DFA
[[nodiscard]] ByteDfa compile_literal_set_dfa(const std::vector<std::string>& literals) {
    ByteDfa dfa;
    dfa.trans.emplace_back();
    dfa.trans.back().fill(kDeadState);
    dfa.accepting.push_back(0);

    for (const std::string& lit : literals) {
        int32_t cur = 0;
        for (unsigned char c : lit) {
            int32_t nxt = dfa.trans[static_cast<size_t>(cur)][c];
            if (nxt == kDeadState) {
                nxt = static_cast<int32_t>(dfa.trans.size());
                dfa.trans.emplace_back();
                dfa.trans.back().fill(kDeadState);
                dfa.accepting.push_back(0);
                dfa.trans[static_cast<size_t>(cur)][c] = nxt;
            }
            cur = nxt;
        }
        dfa.accepting[static_cast<size_t>(cur)] = 1;
    }

    dfa.finalize_metadata();
    return dfa;
}

// -----------------------------------------------------------------------------
// JSON Schema IR & Object Property Key Trie
// -----------------------------------------------------------------------------
struct KeyTrieNode {
    // Small sorted transition vector (memory compact; JSON object keys have low branching factor)
    std::vector<std::pair<uint8_t, int32_t>> children;
    uint64_t reachable_props_mask = 0; // bit i set if property i is reachable from this node
    int32_t terminal_prop_idx = -1;    // >= 0 if a complete property key ends here

    [[nodiscard]] int32_t find_child(uint8_t b) const noexcept {
        for (const auto& [ch, idx] : children) {
            if (ch == b) return idx;
        }
        return kDeadState;
    }
};

struct ObjectProperty {
    std::string raw_key;      // Unescaped key string
    std::string escaped_key;  // JSON-escaped body inside quotes (without surrounding quotes)
    uint32_t schema_node = kNoNode;
    bool required = false;
};

enum class AdditionalPropsMode : uint8_t {
    Disallowed = 0,
    AnyJson = 1,
    SchemaNode = 2,
};

struct SchemaNode {
    enum class Kind : uint8_t {
        AnyJson = 0,
        Null,
        Boolean,
        Integer,
        Number,
        String,
        EnumDfa,
        Object,
        Array,
        Union,
    };

    Kind kind = Kind::AnyJson;

    // String constraints
    uint32_t min_len = 0;
    uint32_t max_len = std::numeric_limits<uint32_t>::max();
    int32_t pattern_dfa_idx = -1;

    // EnumDfa constraints
    int32_t enum_dfa_idx = -1;
    bool enum_is_delimited = false; // true if enum contains numbers/keywords needing boundary check

    // Object constraints
    std::vector<ObjectProperty> properties;
    std::vector<KeyTrieNode> key_trie;
    uint64_t required_mask = 0;
    uint64_t all_props_mask = 0;
    AdditionalPropsMode additional_mode = AdditionalPropsMode::AnyJson;
    uint32_t additional_schema_node = kNoNode;
    uint32_t min_properties = 0;
    uint32_t max_properties = std::numeric_limits<uint32_t>::max();

    // Array constraints
    uint32_t item_node = kNoNode;
    uint32_t min_items = 0;
    uint32_t max_items = std::numeric_limits<uint32_t>::max();

    // Union constraints (anyOf / oneOf / type array)
    std::vector<uint32_t> union_members;
};

[[nodiscard]] std::string json_escape_body(std::string_view s) {
    std::string out;
    out.reserve(s.size());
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
    return out;
}

void build_object_key_trie(SchemaNode& obj_node) {
    obj_node.key_trie.clear();
    obj_node.key_trie.push_back(KeyTrieNode{});
    obj_node.required_mask = 0;
    obj_node.all_props_mask = 0;

    for (size_t idx = 0; idx < obj_node.properties.size(); ++idx) {
        const uint64_t bit = (idx < 64) ? (1ULL << idx) : 0ULL;
        obj_node.all_props_mask |= bit;
        if (obj_node.properties[idx].required) {
            obj_node.required_mask |= bit;
        }
        const std::string& key_body = obj_node.properties[idx].escaped_key;
        int32_t cur = 0;
        obj_node.key_trie[0].reachable_props_mask |= bit;
        for (unsigned char c : key_body) {
            int32_t nxt = obj_node.key_trie[static_cast<size_t>(cur)].find_child(c);
            if (nxt == kDeadState) {
                nxt = static_cast<int32_t>(obj_node.key_trie.size());
                obj_node.key_trie.push_back(KeyTrieNode{});
                obj_node.key_trie[static_cast<size_t>(cur)].children.emplace_back(c, nxt);
            }
            cur = nxt;
            obj_node.key_trie[static_cast<size_t>(cur)].reachable_props_mask |= bit;
        }
        obj_node.key_trie[static_cast<size_t>(cur)].terminal_prop_idx = static_cast<int32_t>(idx);
    }
}

void serialize_json_literal_value(std::string& out, simdjson::dom::element elem) {
    switch (elem.type()) {
        case simdjson::dom::element_type::OBJECT: {
            std::vector<std::pair<std::string_view, simdjson::dom::element>> entries;
            for (auto f : elem.get_object().value()) entries.emplace_back(f.key, f.value);
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            out.push_back('{');
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i > 0) out.push_back(',');
                out.push_back('"');
                out.append(json_escape_body(entries[i].first));
                out.append("\":");
                serialize_json_literal_value(out, entries[i].second);
            }
            out.push_back('}');
            break;
        }
        case simdjson::dom::element_type::ARRAY: {
            out.push_back('[');
            bool first = true;
            for (auto child : elem.get_array().value()) {
                if (!first) out.push_back(',');
                first = false;
                serialize_json_literal_value(out, child);
            }
            out.push_back(']');
            break;
        }
        case simdjson::dom::element_type::STRING:
            out.push_back('"');
            out.append(json_escape_body(elem.get_string().value()));
            out.push_back('"');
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

// -----------------------------------------------------------------------------
// Compact JSON PDA Frame & State
// -----------------------------------------------------------------------------
enum class FrameKind : uint8_t {
    ValueDispatch = 0,
    Keyword,
    EnumDfa,
    Number,
    String,
    Object,
    Array,
};

enum class NumState : uint8_t {
    AfterMinus = 0,
    Zero,
    IntDigits,
    Dot,
    FracDigits,
    Exp,
    ExpSign,
    ExpDigits,
};

enum class StrState : uint8_t {
    Body = 0,
    Escape,
    Hex1,
    Hex2,
    Hex3,
    Hex4,
};

enum class ObjState : uint8_t {
    ExpectKeyOrEnd = 0,
    ExpectKey,
    InSchemaKey,
    InAnyKey,
    InAnyKeyEscape,
    InAnyKeyHex1,
    InAnyKeyHex2,
    InAnyKeyHex3,
    InAnyKeyHex4,
    ExpectColon,
    ExpectCommaOrEnd,
};

enum class ArrState : uint8_t {
    ExpectElemOrEnd = 0,
    ExpectElem,
    ExpectCommaOrEnd,
};

struct Frame {
    FrameKind kind = FrameKind::ValueDispatch;
    uint8_t substate = 0;
    uint8_t utf8_rem = 0;
    uint8_t aux_flag = 0; // Keyword: kw_id; Number: is_integer; Object: matched_is_additional
    uint32_t node_id = 0;
    uint32_t count = 0;         // String: char_count; Object: prop_count; Array: elem_count; Keyword: pos
    int32_t dfa_or_trie = 0;    // String: pattern dfa state; EnumDfa: dfa state; Object: trie node
    uint64_t seen_mask = 0;     // Object: bitmask of seen declared properties
    uint32_t matched_prop = 0;  // Object: matched property index for ExpectColon
    uint32_t _pad = 0;

    bool operator==(const Frame&) const noexcept = default;
};

// Zero-allocation inline PDA frame stack: copies ONLY active depth [0..len) (~64-128 B)
struct FrameStack {
    std::array<Frame, kMaxPdaDepth> elems{};
    uint8_t len = 0;

    FrameStack() = default;
    FrameStack(const FrameStack& o) noexcept : len(o.len) {
        if (len > 0) std::memcpy(elems.data(), o.elems.data(), len * sizeof(Frame));
    }
    FrameStack& operator=(const FrameStack& o) noexcept {
        if (this != &o) {
            len = o.len;
            if (len > 0) std::memcpy(elems.data(), o.elems.data(), len * sizeof(Frame));
        }
        return *this;
    }
    bool operator==(const FrameStack& o) const noexcept {
        if (len != o.len) return false;
        for (uint8_t i = 0; i < len; ++i) {
            if (!(elems[i] == o.elems[i])) return false;
        }
        return true;
    }

    [[nodiscard]] bool empty() const noexcept { return len == 0; }
    [[nodiscard]] size_t size() const noexcept { return len; }
    [[nodiscard]] Frame& back() noexcept { return elems[len - 1]; }
    [[nodiscard]] const Frame& back() const noexcept { return elems[len - 1]; }
    [[nodiscard]] Frame& operator[](size_t i) noexcept { return elems[i]; }
    [[nodiscard]] const Frame& operator[](size_t i) const noexcept { return elems[i]; }
    void push_back(const Frame& f) noexcept { elems[len++] = f; }
    void pop_back() noexcept { --len; }
    [[nodiscard]] const Frame* begin() const noexcept { return elems.data(); }
    [[nodiscard]] const Frame* end() const noexcept { return elems.data() + len; }
};

struct PdaBranch {
    FrameStack stack;
    bool done = false;

    bool operator==(const PdaBranch&) const noexcept = default;
};

} // namespace

// -----------------------------------------------------------------------------
// VocabGrammarIndex::Impl — Precompiled Context-Independent Masks & Byte Buckets
// -----------------------------------------------------------------------------
struct VocabGrammarIndex::Impl {
    struct Span {
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    std::string token_arena;
    std::vector<Span> spans; // size == kGrammarValidVocabSize (200,058)

    // Precompiled 201,088-bit context-independent masks (25,136 B each)
    std::array<uint64_t, kGrammarBitmaskWords> ws_only_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_safe_complete_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_valid_escape_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_trailing_bs_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_close_only_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_close_ws_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_close_comma_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_close_colon_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_close_rbrace_mask{};
    std::array<uint64_t, kGrammarBitmaskWords> str_close_rbracket_mask{};

    // Small context-dependent token lists for unconstrained / minLength StrBody (utf8_rem == 0)
    std::vector<uint32_t> str_utf8_partial_tokens; // safe string prefix ending mid-UTF-8
    std::vector<uint32_t> str_complex_cd_tokens;   // contains '"' with complex suffix or partial \uXXXX
    std::vector<uint32_t> str_all_close_tokens;    // all tokens containing a closing '"' (for minLength>0)

    // First-byte and first-non-WS-byte buckets over [0 .. 199,997]
    std::array<std::vector<uint32_t>, 256> tokens_by_first_byte;
    std::array<std::vector<uint32_t>, 256> ws_prefixed_by_first_nonws;

    [[nodiscard]] inline std::string_view token_sv(uint32_t id) const noexcept {
        const Span& sp = spans[id];
        return std::string_view(token_arena.data() + sp.offset, sp.length);
    }
};

VocabGrammarIndex::VocabGrammarIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VocabGrammarIndex::~VocabGrammarIndex() = default;

std::string_view VocabGrammarIndex::token_bytes(TokenId id) const noexcept {
    if (!impl_ || id < 0 || static_cast<uint32_t>(id) >= kGrammarValidVocabSize) return {};
    return impl_->token_sv(static_cast<uint32_t>(id));
}

Result<std::shared_ptr<const VocabGrammarIndex>> VocabGrammarIndex::build(
    const Tokenizer& tokenizer)
{
    auto impl = std::make_unique<Impl>();
    impl->spans.resize(kGrammarValidVocabSize);
    impl->token_arena.reserve(2 * 1024 * 1024);

    for (uint32_t id = 0; id < kGrammarValidVocabSize; ++id) {
        std::string_view sv = tokenizer.token_bytes(static_cast<TokenId>(id));
        const uint32_t off = static_cast<uint32_t>(impl->token_arena.size());
        impl->token_arena.append(sv);
        impl->spans[id] = Impl::Span{off, static_cast<uint32_t>(sv.size())};
    }

    // Classify every base BPE token [0 .. 199,997]
    for (uint32_t id = 0; id < ModelConfig::real_bpe_vocab_size; ++id) {
        std::string_view sv = impl->token_sv(id);
        if (sv.empty()) continue;

        // 1. First-byte bucket
        const uint8_t b0 = static_cast<uint8_t>(sv[0]);
        impl->tokens_by_first_byte[b0].push_back(id);

        // 2. Whitespace-only vs whitespace-prefixed bucket
        size_t nonws_pos = 0;
        while (nonws_pos < sv.size() && is_json_ws(static_cast<uint8_t>(sv[nonws_pos]))) {
            ++nonws_pos;
        }
        if (nonws_pos == sv.size()) {
            set_bit(impl->ws_only_mask, id);
        } else if (nonws_pos > 0) {
            impl->ws_prefixed_by_first_nonws[static_cast<uint8_t>(sv[nonws_pos])].push_back(id);
        }

        // 3. Classify behavior starting in JSON StrBody (utf8_rem == 0)
        // Simulate JSON string body scanner on sv
        StrState st = StrState::Body;
        uint8_t urem = 0;
        bool valid_str_prefix = true;
        bool saw_escape = false;
        size_t close_quote_pos = std::string_view::npos;

        for (size_t i = 0; i < sv.size(); ++i) {
            const uint8_t b = static_cast<uint8_t>(sv[i]);
            if (st == StrState::Body) {
                if (urem > 0) {
                    if (!advance_utf8_byte(b, urem)) {
                        valid_str_prefix = false;
                        break;
                    }
                } else if (b == '"') {
                    close_quote_pos = i;
                    break;
                } else if (b == '\\') {
                    saw_escape = true;
                    st = StrState::Escape;
                } else if (b < 0x20u) {
                    valid_str_prefix = false;
                    break;
                } else if (b >= 0x80u) {
                    if (!advance_utf8_byte(b, urem)) {
                        valid_str_prefix = false;
                        break;
                    }
                }
            } else if (st == StrState::Escape) {
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' ||
                    b == 'r' || b == 't') {
                    st = StrState::Body;
                } else if (b == 'u') {
                    st = StrState::Hex1;
                } else {
                    valid_str_prefix = false;
                    break;
                }
            } else {
                // Hex1..Hex4
                if (!is_hex_digit(b)) {
                    valid_str_prefix = false;
                    break;
                }
                if (st == StrState::Hex1) st = StrState::Hex2;
                else if (st == StrState::Hex2) st = StrState::Hex3;
                else if (st == StrState::Hex3) st = StrState::Hex4;
                else st = StrState::Body;
            }
        }

        if (!valid_str_prefix) continue;

        if (close_quote_pos == std::string_view::npos) {
            // Token stays inside string without closing
            if (st == StrState::Body && urem == 0) {
                if (!saw_escape) {
                    set_bit(impl->str_safe_complete_mask, id);
                } else {
                    set_bit(impl->str_valid_escape_mask, id);
                }
            } else if (st == StrState::Escape && urem == 0) {
                set_bit(impl->str_trailing_bs_mask, id);
            } else if (st == StrState::Body && urem > 0) {
                impl->str_utf8_partial_tokens.push_back(id);
            } else {
                // Ended mid-\uXXXX escape
                impl->str_complex_cd_tokens.push_back(id);
            }
        } else {
            // Token closes the string at close_quote_pos; inspect suffix after '"'
            impl->str_all_close_tokens.push_back(id);
            std::string_view suffix = sv.substr(close_quote_pos + 1);
            if (suffix.empty()) {
                set_bit(impl->str_close_only_mask, id);
            } else {
                // Check if suffix is <ws+>, or <ws*><single_delim><ws*>
                size_t p = 0;
                while (p < suffix.size() && is_json_ws(static_cast<uint8_t>(suffix[p]))) ++p;
                if (p == suffix.size()) {
                    set_bit(impl->str_close_ws_mask, id);
                } else {
                    const char d = suffix[p];
                    size_t q = p + 1;
                    while (q < suffix.size() && is_json_ws(static_cast<uint8_t>(suffix[q]))) ++q;
                    if (q == suffix.size()) {
                        if (d == ',') set_bit(impl->str_close_comma_mask, id);
                        else if (d == ':') set_bit(impl->str_close_colon_mask, id);
                        else if (d == '}') set_bit(impl->str_close_rbrace_mask, id);
                        else if (d == ']') set_bit(impl->str_close_rbracket_mask, id);
                        else impl->str_complex_cd_tokens.push_back(id);
                    } else {
                        impl->str_complex_cd_tokens.push_back(id);
                    }
                }
            }
        }
    }

    // Hard-zero padding region in every precompiled bitmask
    hard_zero_padding(impl->ws_only_mask);
    hard_zero_padding(impl->str_safe_complete_mask);
    hard_zero_padding(impl->str_valid_escape_mask);
    hard_zero_padding(impl->str_trailing_bs_mask);
    hard_zero_padding(impl->str_close_only_mask);
    hard_zero_padding(impl->str_close_ws_mask);
    hard_zero_padding(impl->str_close_comma_mask);
    hard_zero_padding(impl->str_close_colon_mask);
    hard_zero_padding(impl->str_close_rbrace_mask);
    hard_zero_padding(impl->str_close_rbracket_mask);

    return std::shared_ptr<const VocabGrammarIndex>(new VocabGrammarIndex(std::move(impl)));
}

// -----------------------------------------------------------------------------
// CompiledGrammar::Impl
// -----------------------------------------------------------------------------
struct CompiledGrammar::Impl {
    enum class Mode : uint8_t {
        JsonPda = 0,
        StandaloneRegex,
        TokenWhitelist,
    };

    std::shared_ptr<const VocabGrammarIndex> index;
    Mode mode = Mode::JsonPda;

    // JsonPda schema graph
    std::vector<SchemaNode> nodes;
    uint32_t root_node = 0;

    // Compiled DFAs (for StandaloneRegex, JSON string patterns, and JSON enums)
    std::vector<ByteDfa> dfas;

    // TokenWhitelist mode
    std::array<uint64_t, kGrammarBitmaskWords> whitelist_mask{};
    bool whitelist_repeat = false;

    // Valid stop tokens (e.g., EOS 200006, <|end_message|> 200010)
    std::vector<TokenId> stop_tokens;

    [[nodiscard]] bool is_stop_token(TokenId id) const noexcept {
        for (TokenId st : stop_tokens) {
            if (st == id) return true;
        }
        return false;
    }

    uint32_t add_node(SchemaNode node) {
        uint32_t id = static_cast<uint32_t>(nodes.size());
        nodes.push_back(std::move(node));
        return id;
    }

    int32_t add_dfa(ByteDfa dfa) {
        int32_t id = static_cast<int32_t>(dfas.size());
        dfas.push_back(std::move(dfa));
        return id;
    }
};

CompiledGrammar::CompiledGrammar(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CompiledGrammar::~CompiledGrammar() = default;

namespace {

// Recursive JSON Schema compiler
class JsonSchemaCompiler {
public:
    JsonSchemaCompiler(CompiledGrammar::Impl& out, simdjson::dom::element root_doc)
        : out_(out), root_doc_(root_doc) {
        SchemaNode any;
        any.kind = SchemaNode::Kind::AnyJson;
        any_json_node_ = out_.add_node(std::move(any));
    }

    [[nodiscard]] Result<uint32_t> compile(simdjson::dom::element elem) {
        if (elem.type() == simdjson::dom::element_type::BOOL) {
            if (elem.get_bool().value()) {
                return any_json_node_;
            }
            return make_error(ErrorCode::CompileError, "Boolean 'false' schema accepts no values");
        }
        if (elem.type() != simdjson::dom::element_type::OBJECT) {
            return make_error(ErrorCode::CompileError, "JSON schema node must be an object or boolean");
        }
        simdjson::dom::object obj = elem.get_object().value();

        // Handle local $ref ("#/$defs/Foo" or "#/definitions/Foo")
        if (std::string_view ref_sv; obj["$ref"].get_string().get(ref_sv) == simdjson::SUCCESS) {
            return resolve_ref(ref_sv);
        }

        // Handle "const"
        if (simdjson::dom::element const_el; obj["const"].get(const_el) == simdjson::SUCCESS) {
            std::string lit;
            serialize_json_literal_value(lit, const_el);
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::EnumDfa;
            nd.enum_dfa_idx = out_.add_dfa(compile_literal_set_dfa({lit}));
            nd.enum_is_delimited = (!lit.empty() && lit[0] != '"' && lit[0] != '{' && lit[0] != '[');
            return out_.add_node(std::move(nd));
        }

        // Handle "enum"
        if (simdjson::dom::array enum_arr; obj["enum"].get_array().get(enum_arr) == simdjson::SUCCESS) {
            std::vector<std::string> lits;
            bool delimited = false;
            for (simdjson::dom::element item : enum_arr) {
                std::string lit;
                serialize_json_literal_value(lit, item);
                if (!lit.empty() && lit[0] != '"' && lit[0] != '{' && lit[0] != '[') {
                    delimited = true;
                }
                lits.push_back(std::move(lit));
            }
            if (lits.empty()) {
                return make_error(ErrorCode::CompileError, "Empty enum in JSON schema");
            }
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::EnumDfa;
            nd.enum_dfa_idx = out_.add_dfa(compile_literal_set_dfa(lits));
            nd.enum_is_delimited = delimited;
            return out_.add_node(std::move(nd));
        }

        // Handle "anyOf" / "oneOf"
        for (const char* union_key : {"anyOf", "oneOf"}) {
            if (simdjson::dom::array uarr;
                obj[union_key].get_array().get(uarr) == simdjson::SUCCESS) {
                SchemaNode nd;
                nd.kind = SchemaNode::Kind::Union;
                for (simdjson::dom::element member : uarr) {
                    auto mid = compile(member);
                    if (!mid) return std::unexpected(mid.error());
                    nd.union_members.push_back(*mid);
                }
                if (nd.union_members.empty()) {
                    return make_error(ErrorCode::CompileError, "Empty anyOf/oneOf in JSON schema");
                }
                if (nd.union_members.size() == 1) return nd.union_members[0];
                return out_.add_node(std::move(nd));
            }
        }

        // Handle "type": array of types e.g. ["string", "null"]
        if (simdjson::dom::array tarr; obj["type"].get_array().get(tarr) == simdjson::SUCCESS) {
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::Union;
            for (simdjson::dom::element tel : tarr) {
                std::string_view tname;
                if (tel.get_string().get(tname) != simdjson::SUCCESS) {
                    return make_error(ErrorCode::CompileError, "Non-string entry in type array");
                }
                auto mid = compile_typed_object(tname, obj);
                if (!mid) return std::unexpected(mid.error());
                nd.union_members.push_back(*mid);
            }
            if (nd.union_members.empty()) {
                return make_error(ErrorCode::CompileError, "Empty type array in JSON schema");
            }
            if (nd.union_members.size() == 1) return nd.union_members[0];
            return out_.add_node(std::move(nd));
        }

        // Handle single "type" string (or infer from properties / items)
        std::string_view type_name;
        if (obj["type"].get_string().get(type_name) == simdjson::SUCCESS) {
            return compile_typed_object(type_name, obj);
        }

        // Infer object if "properties" or "required" present
        if (simdjson::dom::element tmp;
            obj["properties"].get(tmp) == simdjson::SUCCESS ||
            obj["required"].get(tmp) == simdjson::SUCCESS) {
            return compile_typed_object("object", obj);
        }
        // Infer array if "items" present
        if (simdjson::dom::element tmp; obj["items"].get(tmp) == simdjson::SUCCESS) {
            return compile_typed_object("array", obj);
        }

        return any_json_node_;
    }

private:
    CompiledGrammar::Impl& out_;
    simdjson::dom::element root_doc_;
    uint32_t any_json_node_ = 0;
    std::unordered_map<std::string, uint32_t> ref_cache_;

    Result<uint32_t> resolve_ref(std::string_view ref_sv) {
        if (auto it = ref_cache_.find(std::string(ref_sv)); it != ref_cache_.end()) {
            return it->second;
        }
        if (!ref_sv.starts_with("#/")) {
            return make_error(ErrorCode::Unsupported,
                              fmt::format("Only local '#/' $ref is supported, got '{}'", ref_sv));
        }
        simdjson::dom::element cur = root_doc_;
        size_t pos = 2;
        while (pos < ref_sv.size()) {
            size_t slash = ref_sv.find('/', pos);
            std::string_view seg = (slash == std::string_view::npos)
                                       ? ref_sv.substr(pos)
                                       : ref_sv.substr(pos, slash - pos);
            if (cur.type() != simdjson::dom::element_type::OBJECT) {
                return make_error(ErrorCode::CompileError,
                                  fmt::format("Failed to resolve $ref '{}'", ref_sv));
            }
            if (cur.get_object().value()[seg].get(cur) != simdjson::SUCCESS) {
                return make_error(ErrorCode::CompileError,
                                  fmt::format("Unresolved $ref '{}'", ref_sv));
            }
            if (slash == std::string_view::npos) break;
            pos = slash + 1;
        }
        // Pre-allocate placeholder for recursive $ref support
        uint32_t placeholder = out_.add_node(SchemaNode{});
        ref_cache_[std::string(ref_sv)] = placeholder;
        auto compiled = compile(cur);
        if (!compiled) return std::unexpected(compiled.error());
        out_.nodes[placeholder] = out_.nodes[*compiled];
        return placeholder;
    }

    Result<uint32_t> compile_typed_object(std::string_view type_name, simdjson::dom::object obj) {
        if (type_name == "null") {
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::Null;
            return out_.add_node(std::move(nd));
        }
        if (type_name == "boolean") {
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::Boolean;
            return out_.add_node(std::move(nd));
        }
        if (type_name == "integer") {
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::Integer;
            return out_.add_node(std::move(nd));
        }
        if (type_name == "number") {
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::Number;
            return out_.add_node(std::move(nd));
        }
        if (type_name == "string") {
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::String;
            if (uint64_t ml = 0; obj["minLength"].get_uint64().get(ml) == simdjson::SUCCESS) {
                nd.min_len = static_cast<uint32_t>(ml);
            }
            if (uint64_t xl = 0; obj["maxLength"].get_uint64().get(xl) == simdjson::SUCCESS) {
                nd.max_len = static_cast<uint32_t>(xl);
            }
            if (nd.min_len > nd.max_len) {
                return make_error(ErrorCode::CompileError, "JSON schema minLength > maxLength");
            }
            if (std::string_view pat; obj["pattern"].get_string().get(pat) == simdjson::SUCCESS) {
                RegexCompiler rc(pat);
                auto dfa_res = rc.compile();
                if (!dfa_res) return std::unexpected(dfa_res.error());
                nd.pattern_dfa_idx = out_.add_dfa(std::move(*dfa_res));
            }
            return out_.add_node(std::move(nd));
        }
        if (type_name == "array") {
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::Array;
            nd.item_node = any_json_node_;
            if (uint64_t mi = 0; obj["minItems"].get_uint64().get(mi) == simdjson::SUCCESS) {
                nd.min_items = static_cast<uint32_t>(mi);
            }
            if (uint64_t xi = 0; obj["maxItems"].get_uint64().get(xi) == simdjson::SUCCESS) {
                nd.max_items = static_cast<uint32_t>(xi);
            }
            if (nd.min_items > nd.max_items) {
                return make_error(ErrorCode::CompileError, "JSON schema minItems > maxItems");
            }
            if (simdjson::dom::element items_el;
                obj["items"].get(items_el) == simdjson::SUCCESS) {
                auto cid = compile(items_el);
                if (!cid) return std::unexpected(cid.error());
                nd.item_node = *cid;
            }
            return out_.add_node(std::move(nd));
        }
        if (type_name == "object") {
            const uint32_t node_id = out_.add_node(SchemaNode{});
            SchemaNode nd;
            nd.kind = SchemaNode::Kind::Object;

            std::set<std::string> req_set;
            if (simdjson::dom::array rarr;
                obj["required"].get_array().get(rarr) == simdjson::SUCCESS) {
                for (simdjson::dom::element rel : rarr) {
                    if (std::string_view rk; rel.get_string().get(rk) == simdjson::SUCCESS) {
                        req_set.emplace(rk);
                    }
                }
            }

            if (uint64_t mp = 0; obj["minProperties"].get_uint64().get(mp) == simdjson::SUCCESS) {
                nd.min_properties = static_cast<uint32_t>(mp);
            }
            if (uint64_t xp = 0; obj["maxProperties"].get_uint64().get(xp) == simdjson::SUCCESS) {
                nd.max_properties = static_cast<uint32_t>(xp);
            }

            if (simdjson::dom::object props;
                obj["properties"].get_object().get(props) == simdjson::SUCCESS) {
                for (auto field : props) {
                    if (nd.properties.size() >= 64) {
                        return make_error(ErrorCode::Unsupported,
                                          "JSON object schema supports up to 64 declared properties");
                    }
                    auto child_id = compile(field.value);
                    if (!child_id) return std::unexpected(child_id.error());
                    ObjectProperty prop;
                    prop.raw_key = std::string(field.key);
                    prop.escaped_key = json_escape_body(field.key);
                    prop.schema_node = *child_id;
                    prop.required = req_set.contains(prop.raw_key);
                    nd.properties.push_back(std::move(prop));
                }
            }

            // Ensure any required key not explicitly listed in properties is still tracked
            for (const std::string& rk : req_set) {
                bool found = false;
                for (const auto& p : nd.properties) {
                    if (p.raw_key == rk) {
                        found = true;
                        break;
                    }
                }
                if (!found && nd.properties.size() < 64) {
                    ObjectProperty prop;
                    prop.raw_key = rk;
                    prop.escaped_key = json_escape_body(rk);
                    prop.schema_node = any_json_node_;
                    prop.required = true;
                    nd.properties.push_back(std::move(prop));
                }
            }

            // Handle additionalProperties
            if (simdjson::dom::element ap_el;
                obj["additionalProperties"].get(ap_el) == simdjson::SUCCESS) {
                if (ap_el.type() == simdjson::dom::element_type::BOOL) {
                    nd.additional_mode = ap_el.get_bool().value()
                                             ? AdditionalPropsMode::AnyJson
                                             : AdditionalPropsMode::Disallowed;
                    nd.additional_schema_node = any_json_node_;
                } else {
                    auto ap_node = compile(ap_el);
                    if (!ap_node) return std::unexpected(ap_node.error());
                    nd.additional_mode = AdditionalPropsMode::SchemaNode;
                    nd.additional_schema_node = *ap_node;
                }
            } else {
                nd.additional_mode = AdditionalPropsMode::AnyJson;
                nd.additional_schema_node = any_json_node_;
            }

            build_object_key_trie(nd);
            if (nd.min_properties > nd.max_properties) {
                return make_error(ErrorCode::CompileError, "JSON schema minProperties > maxProperties");
            }
            if (static_cast<uint32_t>(std::popcount(nd.required_mask)) > nd.max_properties) {
                return make_error(ErrorCode::CompileError,
                                  "JSON schema required property count exceeds maxProperties");
            }
            if (nd.additional_mode == AdditionalPropsMode::Disallowed &&
                nd.min_properties > nd.properties.size()) {
                return make_error(ErrorCode::CompileError,
                                  "JSON schema minProperties exceeds declared properties with additionalProperties:false");
            }
            out_.nodes[node_id] = std::move(nd);
            return node_id;
        }

        return make_error(ErrorCode::CompileError,
                          fmt::format("Unsupported JSON schema type '{}'", type_name));
    }
};

} // namespace

// -----------------------------------------------------------------------------
// CompiledGrammar Factory Methods
// -----------------------------------------------------------------------------
Result<std::shared_ptr<const CompiledGrammar>> CompiledGrammar::from_json(
    std::shared_ptr<const VocabGrammarIndex> index,
    std::vector<TokenId> stop_tokens)
{
    if (!index) {
        return make_error(ErrorCode::InvalidArgument, "VocabGrammarIndex must not be null");
    }
    auto impl = std::make_unique<Impl>();
    impl->index = std::move(index);
    impl->mode = Impl::Mode::JsonPda;
    impl->stop_tokens = std::move(stop_tokens);

    SchemaNode any;
    any.kind = SchemaNode::Kind::AnyJson;
    impl->root_node = impl->add_node(std::move(any));

    return std::shared_ptr<const CompiledGrammar>(new CompiledGrammar(std::move(impl)));
}

Result<std::shared_ptr<const CompiledGrammar>> CompiledGrammar::from_json_schema(
    std::shared_ptr<const VocabGrammarIndex> index,
    std::string_view schema_json,
    std::vector<TokenId> stop_tokens)
{
    if (!index) {
        return make_error(ErrorCode::InvalidArgument, "VocabGrammarIndex must not be null");
    }

    simdjson::dom::parser parser;
    simdjson::padded_string padded(schema_json.data(), schema_json.size());
    simdjson::dom::element doc;
    if (auto err = parser.parse(padded).get(doc); err) {
        return make_error(ErrorCode::InvalidArgument,
                          fmt::format("Invalid JSON schema document: {}",
                                      simdjson::error_message(err)));
    }

    auto impl = std::make_unique<Impl>();
    impl->index = std::move(index);
    impl->mode = Impl::Mode::JsonPda;
    impl->stop_tokens = std::move(stop_tokens);

    JsonSchemaCompiler compiler(*impl, doc);
    auto root_res = compiler.compile(doc);
    if (!root_res) return std::unexpected(root_res.error());
    impl->root_node = *root_res;

    return std::shared_ptr<const CompiledGrammar>(new CompiledGrammar(std::move(impl)));
}

Result<std::shared_ptr<const CompiledGrammar>> CompiledGrammar::from_regex(
    std::shared_ptr<const VocabGrammarIndex> index,
    std::string_view regex_pattern,
    std::vector<TokenId> stop_tokens)
{
    if (!index) {
        return make_error(ErrorCode::InvalidArgument, "VocabGrammarIndex must not be null");
    }
    RegexCompiler rc(regex_pattern);
    auto dfa_res = rc.compile();
    if (!dfa_res) return std::unexpected(dfa_res.error());

    auto impl = std::make_unique<Impl>();
    impl->index = std::move(index);
    impl->mode = Impl::Mode::StandaloneRegex;
    impl->stop_tokens = std::move(stop_tokens);
    impl->add_dfa(std::move(*dfa_res));

    return std::shared_ptr<const CompiledGrammar>(new CompiledGrammar(std::move(impl)));
}

Result<std::shared_ptr<const CompiledGrammar>> CompiledGrammar::from_token_whitelist(
    std::shared_ptr<const VocabGrammarIndex> index,
    std::span<const TokenId> allowed_tokens,
    bool repeat,
    std::vector<TokenId> stop_tokens)
{
    if (!index) {
        return make_error(ErrorCode::InvalidArgument, "VocabGrammarIndex must not be null");
    }
    auto impl = std::make_unique<Impl>();
    impl->index = std::move(index);
    impl->mode = Impl::Mode::TokenWhitelist;
    impl->whitelist_repeat = repeat;
    impl->stop_tokens = std::move(stop_tokens);
    impl->whitelist_mask.fill(0ULL);
    for (TokenId id : allowed_tokens) {
        if (id >= 0 && static_cast<uint32_t>(id) < kGrammarValidVocabSize) {
            set_bit(impl->whitelist_mask, static_cast<uint32_t>(id));
        }
    }
    hard_zero_padding(impl->whitelist_mask);

    return std::shared_ptr<const CompiledGrammar>(new CompiledGrammar(std::move(impl)));
}

// -----------------------------------------------------------------------------
// JSON PDA Byte-Level Transition Engine
// -----------------------------------------------------------------------------
namespace {

constexpr std::array<std::string_view, 3> kKeywords = {"true", "false", "null"};

// Expand any top ValueDispatch pointing to a Union into concrete branch copies
void expand_unions(const CompiledGrammar::Impl& g, std::vector<PdaBranch>& branches) {
    bool changed = true;
    while (changed) {
        changed = false;
        std::vector<PdaBranch> next;
        next.reserve(branches.size());
        for (auto& br : branches) {
            if (!br.done && !br.stack.empty() &&
                br.stack.back().kind == FrameKind::ValueDispatch) {
                const SchemaNode& nd = g.nodes[br.stack.back().node_id];
                if (nd.kind == SchemaNode::Kind::Union) {
                    changed = true;
                    for (uint32_t member : nd.union_members) {
                        if (next.size() >= kMaxActiveBranches) break;
                        PdaBranch copy = br;
                        copy.stack.back().node_id = member;
                        next.push_back(std::move(copy));
                    }
                    continue;
                }
            }
            if (next.size() < kMaxActiveBranches) {
                next.push_back(std::move(br));
            }
        }
        branches = std::move(next);
    }
}

[[nodiscard]] bool is_number_accepting(uint8_t sub) noexcept {
    const auto ns = static_cast<NumState>(sub);
    return ns == NumState::Zero || ns == NumState::IntDigits ||
           ns == NumState::FracDigits || ns == NumState::ExpDigits;
}

[[nodiscard]] bool branch_is_accepting(const CompiledGrammar::Impl& g, const PdaBranch& br) noexcept {
    if (br.done || br.stack.empty()) return true;
    if (br.stack.size() == 1) {
        const Frame& f = br.stack[0];
        if (f.kind == FrameKind::Number && is_number_accepting(f.substate)) return true;
        if (f.kind == FrameKind::EnumDfa) {
            const SchemaNode& nd = g.nodes[f.node_id];
            return g.dfas[static_cast<size_t>(nd.enum_dfa_idx)].is_accepting(f.dfa_or_trie);
        }
    }
    return false;
}

// Advance a single PDA branch by one byte, dynamically expanding any encountered Union nodes.
// If a Union splits into >1 surviving branches on byte b, additional branches are appended to extra_branches.
[[nodiscard]] bool step_pda_branch_byte(
    const CompiledGrammar::Impl& g,
    PdaBranch& br,
    uint8_t b,
    int recursion_budget = 8,
    std::vector<PdaBranch>* extra_branches = nullptr)
{
    if (recursion_budget <= 0) return false;

    if (br.done || br.stack.empty()) {
        br.done = true;
        return is_json_ws(b);
    }

    Frame& f = br.stack.back();

    switch (f.kind) {
        case FrameKind::ValueDispatch: {
            if (is_json_ws(b)) return true;
            const uint32_t nid = f.node_id;
            const SchemaNode& nd = g.nodes[nid];

            if (nd.kind == SchemaNode::Kind::Union) {
                bool any_ok = false;
                PdaBranch first_winner;
                for (uint32_t member : nd.union_members) {
                    PdaBranch sub = br;
                    sub.stack.back().node_id = member;
                    if (step_pda_branch_byte(g, sub, b, recursion_budget - 1, extra_branches)) {
                        if (!any_ok) {
                            first_winner = std::move(sub);
                            any_ok = true;
                        } else if (extra_branches && extra_branches->size() < kMaxActiveBranches) {
                            extra_branches->push_back(std::move(sub));
                        }
                    }
                }
                if (!any_ok) return false;
                br = std::move(first_winner);
                return true;
            }

            auto enter_primitive = [&](SchemaNode::Kind k) -> bool {
                switch (k) {
                    case SchemaNode::Kind::Null:
                        if (b != 'n') return false;
                        f = Frame{.kind = FrameKind::Keyword, .aux_flag = 2, .count = 1};
                        return true;
                    case SchemaNode::Kind::Boolean:
                        if (b == 't') {
                            f = Frame{.kind = FrameKind::Keyword, .aux_flag = 0, .count = 1};
                            return true;
                        }
                        if (b == 'f') {
                            f = Frame{.kind = FrameKind::Keyword, .aux_flag = 1, .count = 1};
                            return true;
                        }
                        return false;
                    case SchemaNode::Kind::Integer:
                    case SchemaNode::Kind::Number: {
                        const uint8_t is_int = (k == SchemaNode::Kind::Integer) ? 1 : 0;
                        if (b == '-') {
                            f = Frame{.kind = FrameKind::Number,
                                      .substate = static_cast<uint8_t>(NumState::AfterMinus),
                                      .aux_flag = is_int};
                            return true;
                        }
                        if (b == '0') {
                            f = Frame{.kind = FrameKind::Number,
                                      .substate = static_cast<uint8_t>(NumState::Zero),
                                      .aux_flag = is_int};
                            return true;
                        }
                        if (b >= '1' && b <= '9') {
                            f = Frame{.kind = FrameKind::Number,
                                      .substate = static_cast<uint8_t>(NumState::IntDigits),
                                      .aux_flag = is_int};
                            return true;
                        }
                        return false;
                    }
                    case SchemaNode::Kind::String:
                        if (b != '"') return false;
                        f = Frame{.kind = FrameKind::String,
                                  .substate = static_cast<uint8_t>(StrState::Body),
                                  .node_id = nid,
                                  .dfa_or_trie = 0};
                        return true;
                    case SchemaNode::Kind::Object:
                        if (b != '{') return false;
                        f = Frame{.kind = FrameKind::Object,
                                  .substate = static_cast<uint8_t>(ObjState::ExpectKeyOrEnd),
                                  .node_id = nid};
                        return true;
                    case SchemaNode::Kind::Array:
                        if (b != '[') return false;
                        f = Frame{.kind = FrameKind::Array,
                                  .substate = static_cast<uint8_t>(ArrState::ExpectElemOrEnd),
                                  .node_id = nid};
                        return true;
                    default:
                        return false;
                }
            };

            if (nd.kind == SchemaNode::Kind::AnyJson) {
                if (b == '{') {
                    f = Frame{.kind = FrameKind::Object,
                              .substate = static_cast<uint8_t>(ObjState::ExpectKeyOrEnd),
                              .node_id = nid};
                    return true;
                }
                if (b == '[') {
                    f = Frame{.kind = FrameKind::Array,
                              .substate = static_cast<uint8_t>(ArrState::ExpectElemOrEnd),
                              .node_id = nid};
                    return true;
                }
                if (b == '"') return enter_primitive(SchemaNode::Kind::String);
                if (b == '-' || (b >= '0' && b <= '9')) return enter_primitive(SchemaNode::Kind::Number);
                if (b == 't' || b == 'f') return enter_primitive(SchemaNode::Kind::Boolean);
                if (b == 'n') return enter_primitive(SchemaNode::Kind::Null);
                return false;
            }
            if (nd.kind == SchemaNode::Kind::EnumDfa) {
                const ByteDfa& dfa = g.dfas[static_cast<size_t>(nd.enum_dfa_idx)];
                int32_t nxt = dfa.step(0, b);
                if (nxt == kDeadState) return false;
                // If DFA accepts immediately AND has no outgoing edges, pop right away
                if (dfa.is_accepting(nxt) && dfa.allowed_bytes[static_cast<size_t>(nxt)].empty()) {
                    br.stack.pop_back();
                    if (br.stack.empty()) br.done = true;
                } else {
                    f = Frame{.kind = FrameKind::EnumDfa, .node_id = nid, .dfa_or_trie = nxt};
                }
                return true;
            }
            return enter_primitive(nd.kind);
        }

        case FrameKind::Keyword: {
            std::string_view kw = kKeywords[f.aux_flag];
            if (b != static_cast<uint8_t>(kw[f.count])) return false;
            ++f.count;
            if (f.count == kw.size()) {
                br.stack.pop_back();
                if (br.stack.empty()) br.done = true;
            }
            return true;
        }

        case FrameKind::EnumDfa: {
            const SchemaNode& nd = g.nodes[f.node_id];
            const ByteDfa& dfa = g.dfas[static_cast<size_t>(nd.enum_dfa_idx)];
            int32_t nxt = dfa.step(f.dfa_or_trie, b);
            if (nxt != kDeadState) {
                if (dfa.is_accepting(nxt) && dfa.allowed_bytes[static_cast<size_t>(nxt)].empty()) {
                    br.stack.pop_back();
                    if (br.stack.empty()) br.done = true;
                } else {
                    f.dfa_or_trie = nxt;
                }
                return true;
            }
            if (dfa.is_accepting(f.dfa_or_trie)) {
                br.stack.pop_back();
                if (br.stack.empty()) br.done = true;
                return step_pda_branch_byte(g, br, b, recursion_budget - 1, extra_branches);
            }
            return false;
        }

        case FrameKind::Number: {
            const bool is_int = (f.aux_flag != 0);
            const auto ns = static_cast<NumState>(f.substate);
            switch (ns) {
                case NumState::AfterMinus:
                    if (b == '0') { f.substate = static_cast<uint8_t>(NumState::Zero); return true; }
                    if (b >= '1' && b <= '9') { f.substate = static_cast<uint8_t>(NumState::IntDigits); return true; }
                    return false;
                case NumState::Zero:
                    if (!is_int && b == '.') { f.substate = static_cast<uint8_t>(NumState::Dot); return true; }
                    if (!is_int && (b == 'e' || b == 'E')) { f.substate = static_cast<uint8_t>(NumState::Exp); return true; }
                    br.stack.pop_back();
                    if (br.stack.empty()) br.done = true;
                    return step_pda_branch_byte(g, br, b, recursion_budget - 1, extra_branches);
                case NumState::IntDigits:
                    if (b >= '0' && b <= '9') return true;
                    if (!is_int && b == '.') { f.substate = static_cast<uint8_t>(NumState::Dot); return true; }
                    if (!is_int && (b == 'e' || b == 'E')) { f.substate = static_cast<uint8_t>(NumState::Exp); return true; }
                    br.stack.pop_back();
                    if (br.stack.empty()) br.done = true;
                    return step_pda_branch_byte(g, br, b, recursion_budget - 1, extra_branches);
                case NumState::Dot:
                    if (b >= '0' && b <= '9') { f.substate = static_cast<uint8_t>(NumState::FracDigits); return true; }
                    return false;
                case NumState::FracDigits:
                    if (b >= '0' && b <= '9') return true;
                    if (b == 'e' || b == 'E') { f.substate = static_cast<uint8_t>(NumState::Exp); return true; }
                    br.stack.pop_back();
                    if (br.stack.empty()) br.done = true;
                    return step_pda_branch_byte(g, br, b, recursion_budget - 1, extra_branches);
                case NumState::Exp:
                    if (b == '+' || b == '-') { f.substate = static_cast<uint8_t>(NumState::ExpSign); return true; }
                    if (b >= '0' && b <= '9') { f.substate = static_cast<uint8_t>(NumState::ExpDigits); return true; }
                    return false;
                case NumState::ExpSign:
                    if (b >= '0' && b <= '9') { f.substate = static_cast<uint8_t>(NumState::ExpDigits); return true; }
                    return false;
                case NumState::ExpDigits:
                    if (b >= '0' && b <= '9') return true;
                    br.stack.pop_back();
                    if (br.stack.empty()) br.done = true;
                    return step_pda_branch_byte(g, br, b, recursion_budget - 1, extra_branches);
            }
            return false;
        }

        case FrameKind::String: {
            const SchemaNode& nd = g.nodes[f.node_id];
            const bool has_pat = (nd.kind == SchemaNode::Kind::String && nd.pattern_dfa_idx >= 0);
            const uint32_t min_l = (nd.kind == SchemaNode::Kind::String) ? nd.min_len : 0u;
            const uint32_t max_l = (nd.kind == SchemaNode::Kind::String)
                                       ? nd.max_len
                                       : std::numeric_limits<uint32_t>::max();
            const auto ss = static_cast<StrState>(f.substate);

            if (ss == StrState::Body) {
                if (f.utf8_rem > 0) {
                    if (!advance_utf8_byte(b, f.utf8_rem)) return false;
                    if (has_pat) {
                        f.dfa_or_trie = g.dfas[static_cast<size_t>(nd.pattern_dfa_idx)].step(f.dfa_or_trie, b);
                        if (f.dfa_or_trie == kDeadState) return false;
                    }
                    return true;
                }
                if (b == '"') {
                    if (f.count < min_l) return false;
                    if (has_pat &&
                        !g.dfas[static_cast<size_t>(nd.pattern_dfa_idx)].is_accepting(f.dfa_or_trie)) {
                        return false;
                    }
                    br.stack.pop_back();
                    if (br.stack.empty()) br.done = true;
                    return true;
                }
                if (b == '\\') {
                    if (f.count >= max_l) return false;
                    f.substate = static_cast<uint8_t>(StrState::Escape);
                    return true;
                }
                if (b < 0x20u) return false;
                if (f.count >= max_l) return false;
                if (b >= 0x80u) {
                    if (!advance_utf8_byte(b, f.utf8_rem)) return false;
                }
                ++f.count;
                if (has_pat) {
                    f.dfa_or_trie = g.dfas[static_cast<size_t>(nd.pattern_dfa_idx)].step(f.dfa_or_trie, b);
                    if (f.dfa_or_trie == kDeadState) return false;
                }
                return true;
            }
            if (ss == StrState::Escape) {
                uint8_t decoded = 0;
                switch (b) {
                    case '"':  decoded = '"'; break;
                    case '\\': decoded = '\\'; break;
                    case '/':  decoded = '/'; break;
                    case 'b':  decoded = '\b'; break;
                    case 'f':  decoded = '\f'; break;
                    case 'n':  decoded = '\n'; break;
                    case 'r':  decoded = '\r'; break;
                    case 't':  decoded = '\t'; break;
                    case 'u':
                        f.substate = static_cast<uint8_t>(StrState::Hex1);
                        return true;
                    default:
                        return false;
                }
                f.substate = static_cast<uint8_t>(StrState::Body);
                ++f.count;
                if (has_pat) {
                    f.dfa_or_trie = g.dfas[static_cast<size_t>(nd.pattern_dfa_idx)].step(f.dfa_or_trie, decoded);
                    if (f.dfa_or_trie == kDeadState) return false;
                }
                return true;
            }
            // Hex1..Hex4
            if (!is_hex_digit(b)) return false;
            if (ss == StrState::Hex1) f.substate = static_cast<uint8_t>(StrState::Hex2);
            else if (ss == StrState::Hex2) f.substate = static_cast<uint8_t>(StrState::Hex3);
            else if (ss == StrState::Hex3) f.substate = static_cast<uint8_t>(StrState::Hex4);
            else {
                f.substate = static_cast<uint8_t>(StrState::Body);
                ++f.count;
                // Pattern DFA cannot accurately track arbitrary \uXXXX without decoding; reject if pattern active
                if (has_pat) return false;
            }
            return true;
        }

        case FrameKind::Object: {
            const SchemaNode& nd = g.nodes[f.node_id];
            const bool is_generic = (nd.kind == SchemaNode::Kind::AnyJson);
            const uint64_t req_mask = is_generic ? 0ULL : nd.required_mask;
            const uint64_t all_mask = is_generic ? 0ULL : nd.all_props_mask;
            const bool allow_add = is_generic || (nd.additional_mode != AdditionalPropsMode::Disallowed);
            const uint32_t min_p = is_generic ? 0u : nd.min_properties;
            const uint32_t max_p = is_generic ? std::numeric_limits<uint32_t>::max() : nd.max_properties;
            const auto os = static_cast<ObjState>(f.substate);

            const uint32_t missing_req =
                is_generic ? 0u : static_cast<uint32_t>(std::popcount(req_mask & ~f.seen_mask));
            const uint32_t remaining_slots = (max_p > f.count) ? (max_p - f.count) : 0u;
            const bool must_be_required = (!is_generic && missing_req > 0 && remaining_slots <= missing_req);

            auto can_close_obj = [&]() -> bool {
                return ((f.seen_mask & req_mask) == req_mask) && (f.count >= min_p);
            };
            auto can_start_key = [&]() -> bool {
                if (remaining_slots == 0) return false;
                if (must_be_required) return true; // missing_req > 0 guarantees unseen required key exists
                if (allow_add) return true;
                return (f.seen_mask & all_mask) != all_mask;
            };

            switch (os) {
                case ObjState::ExpectKeyOrEnd:
                    if (is_json_ws(b)) return true;
                    if (b == '}') {
                        if (!can_close_obj()) return false;
                        br.stack.pop_back();
                        if (br.stack.empty()) br.done = true;
                        return true;
                    }
                    if (b == '"') {
                        if (!can_start_key()) return false;
                        if (!allow_add || must_be_required) {
                            f.substate = static_cast<uint8_t>(ObjState::InSchemaKey);
                            f.dfa_or_trie = 0;
                            f.aux_flag = must_be_required ? 1 : 0;
                        } else {
                            f.substate = static_cast<uint8_t>(ObjState::InAnyKey);
                            f.dfa_or_trie = is_generic ? kDeadState : 0;
                            f.utf8_rem = 0;
                            f.aux_flag = 0;
                        }
                        return true;
                    }
                    return false;

                case ObjState::ExpectKey:
                    if (is_json_ws(b)) return true;
                    if (b == '"') {
                        if (!can_start_key()) return false;
                        if (!allow_add || must_be_required) {
                            f.substate = static_cast<uint8_t>(ObjState::InSchemaKey);
                            f.dfa_or_trie = 0;
                            f.aux_flag = must_be_required ? 1 : 0;
                        } else {
                            f.substate = static_cast<uint8_t>(ObjState::InAnyKey);
                            f.dfa_or_trie = is_generic ? kDeadState : 0;
                            f.utf8_rem = 0;
                            f.aux_flag = 0;
                        }
                        return true;
                    }
                    return false;

                case ObjState::InSchemaKey: {
                    const KeyTrieNode& tn = nd.key_trie[static_cast<size_t>(f.dfa_or_trie)];
                    const uint64_t allowed_props =
                        (f.aux_flag != 0) ? (req_mask & ~f.seen_mask) : (all_mask & ~f.seen_mask);
                    if (b == '"') {
                        if (tn.terminal_prop_idx < 0) return false;
                        const uint64_t bit = 1ULL << static_cast<uint32_t>(tn.terminal_prop_idx);
                        if ((allowed_props & bit) == 0) return false; // duplicate or non-required when slots tight
                        f.seen_mask |= bit;
                        ++f.count;
                        f.matched_prop = static_cast<uint32_t>(tn.terminal_prop_idx);
                        f.aux_flag = 0;
                        f.substate = static_cast<uint8_t>(ObjState::ExpectColon);
                        return true;
                    }
                    int32_t nxt = tn.find_child(b);
                    if (nxt == kDeadState) return false;
                    // O(1) unseen-property (and required-only when maxProperties is tight) pruning!
                    if ((nd.key_trie[static_cast<size_t>(nxt)].reachable_props_mask & allowed_props) == 0) {
                        return false;
                    }
                    f.dfa_or_trie = nxt;
                    return true;
                }

                case ObjState::InAnyKey:
                    if (f.utf8_rem > 0) {
                        if (!advance_utf8_byte(b, f.utf8_rem)) return false;
                        if (f.dfa_or_trie != kDeadState) {
                            f.dfa_or_trie = nd.key_trie[static_cast<size_t>(f.dfa_or_trie)].find_child(b);
                        }
                        return true;
                    }
                    if (b == '"') {
                        if (!is_generic && f.dfa_or_trie != kDeadState) {
                            int32_t tidx = nd.key_trie[static_cast<size_t>(f.dfa_or_trie)].terminal_prop_idx;
                            if (tidx >= 0) {
                                const uint64_t bit = 1ULL << static_cast<uint32_t>(tidx);
                                if ((f.seen_mask & bit) != 0) return false;
                                f.seen_mask |= bit;
                                f.matched_prop = static_cast<uint32_t>(tidx);
                                f.aux_flag = 0;
                            } else {
                                f.aux_flag = 1;
                            }
                        } else {
                            f.aux_flag = 1;
                        }
                        ++f.count;
                        f.substate = static_cast<uint8_t>(ObjState::ExpectColon);
                        return true;
                    }
                    if (b == '\\') {
                        f.substate = static_cast<uint8_t>(ObjState::InAnyKeyEscape);
                        if (f.dfa_or_trie != kDeadState) {
                            f.dfa_or_trie = nd.key_trie[static_cast<size_t>(f.dfa_or_trie)].find_child(b);
                        }
                        return true;
                    }
                    if (b < 0x20u) return false;
                    if (b >= 0x80u && !advance_utf8_byte(b, f.utf8_rem)) return false;
                    if (f.dfa_or_trie != kDeadState) {
                        f.dfa_or_trie = nd.key_trie[static_cast<size_t>(f.dfa_or_trie)].find_child(b);
                    }
                    return true;

                case ObjState::InAnyKeyEscape:
                    if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' ||
                        b == 'r' || b == 't') {
                        f.substate = static_cast<uint8_t>(ObjState::InAnyKey);
                        if (f.dfa_or_trie != kDeadState) {
                            f.dfa_or_trie = nd.key_trie[static_cast<size_t>(f.dfa_or_trie)].find_child(b);
                        }
                        return true;
                    }
                    if (b == 'u') {
                        f.substate = static_cast<uint8_t>(ObjState::InAnyKeyHex1);
                        f.dfa_or_trie = kDeadState;
                        return true;
                    }
                    return false;

                case ObjState::InAnyKeyHex1:
                case ObjState::InAnyKeyHex2:
                case ObjState::InAnyKeyHex3:
                case ObjState::InAnyKeyHex4:
                    if (!is_hex_digit(b)) return false;
                    if (os == ObjState::InAnyKeyHex1) f.substate = static_cast<uint8_t>(ObjState::InAnyKeyHex2);
                    else if (os == ObjState::InAnyKeyHex2) f.substate = static_cast<uint8_t>(ObjState::InAnyKeyHex3);
                    else if (os == ObjState::InAnyKeyHex3) f.substate = static_cast<uint8_t>(ObjState::InAnyKeyHex4);
                    else f.substate = static_cast<uint8_t>(ObjState::InAnyKey);
                    return true;

                case ObjState::ExpectColon:
                    if (is_json_ws(b)) return true;
                    if (b != ':') return false;
                    if (br.stack.size() >= kMaxPdaDepth) return false;
                    {
                        uint32_t child_node = f.node_id; // AnyJson self-node if generic
                        if (!is_generic) {
                            child_node = (f.aux_flag == 0)
                                             ? nd.properties[f.matched_prop].schema_node
                                             : nd.additional_schema_node;
                        }
                        f.substate = static_cast<uint8_t>(ObjState::ExpectCommaOrEnd);
                        br.stack.push_back(Frame{.kind = FrameKind::ValueDispatch, .node_id = child_node});
                    }
                    return true;

                case ObjState::ExpectCommaOrEnd:
                    if (is_json_ws(b)) return true;
                    if (b == '}') {
                        if (!can_close_obj()) return false;
                        br.stack.pop_back();
                        if (br.stack.empty()) br.done = true;
                        return true;
                    }
                    if (b == ',') {
                        if (!can_start_key()) return false;
                        f.substate = static_cast<uint8_t>(ObjState::ExpectKey);
                        return true;
                    }
                    return false;
            }
            return false;
        }

        case FrameKind::Array: {
            const SchemaNode& nd = g.nodes[f.node_id];
            const bool is_generic = (nd.kind == SchemaNode::Kind::AnyJson);
            const uint32_t item_nid = is_generic ? f.node_id : nd.item_node;
            const uint32_t min_i = is_generic ? 0u : nd.min_items;
            const uint32_t max_i = is_generic ? std::numeric_limits<uint32_t>::max() : nd.max_items;
            const auto as = static_cast<ArrState>(f.substate);

            switch (as) {
                case ArrState::ExpectElemOrEnd:
                    if (is_json_ws(b)) return true;
                    if (b == ']') {
                        if (f.count < min_i) return false;
                        br.stack.pop_back();
                        if (br.stack.empty()) br.done = true;
                        return true;
                    }
                    if (f.count >= max_i || br.stack.size() >= kMaxPdaDepth) return false;
                    ++f.count;
                    f.substate = static_cast<uint8_t>(ArrState::ExpectCommaOrEnd);
                    br.stack.push_back(Frame{.kind = FrameKind::ValueDispatch, .node_id = item_nid});
                    return step_pda_branch_byte(g, br, b, recursion_budget - 1, extra_branches);

                case ArrState::ExpectElem:
                    if (is_json_ws(b)) return true;
                    if (f.count >= max_i || br.stack.size() >= kMaxPdaDepth) return false;
                    ++f.count;
                    f.substate = static_cast<uint8_t>(ArrState::ExpectCommaOrEnd);
                    br.stack.push_back(Frame{.kind = FrameKind::ValueDispatch, .node_id = item_nid});
                    return step_pda_branch_byte(g, br, b, recursion_budget - 1, extra_branches);

                case ArrState::ExpectCommaOrEnd:
                    if (is_json_ws(b)) return true;
                    if (b == ']') {
                        if (f.count < min_i) return false;
                        br.stack.pop_back();
                        if (br.stack.empty()) br.done = true;
                        return true;
                    }
                    if (b == ',') {
                        if (f.count >= max_i) return false;
                        f.substate = static_cast<uint8_t>(ArrState::ExpectElem);
                        return true;
                    }
                    return false;
            }
            return false;
        }
    }
    return false;
}

// Advance a set of PDA branches by one byte (handling Union expansions and dedup).
[[nodiscard]] bool step_branches_byte(
    const CompiledGrammar::Impl& g,
    std::vector<PdaBranch>& branches,
    uint8_t b)
{
    expand_unions(g, branches);
    std::vector<PdaBranch> alive;
    alive.reserve(branches.size());
    std::vector<PdaBranch> extra;
    for (auto& br : branches) {
        extra.clear();
        if (step_pda_branch_byte(g, br, b, 8, &extra)) {
            if (std::find(alive.begin(), alive.end(), br) == alive.end()) {
                alive.push_back(std::move(br));
            }
            for (auto& eb : extra) {
                if (alive.size() < kMaxActiveBranches &&
                    std::find(alive.begin(), alive.end(), eb) == alive.end()) {
                    alive.push_back(std::move(eb));
                }
            }
        }
    }
    if (alive.empty()) return false;
    expand_unions(g, alive);
    branches = std::move(alive);
    return true;
}

// Fast non-allocating dry-run check for whether a single PdaBranch accepts all bytes in sv.
// Handles nested and ambiguous Union expansions cleanly.
[[nodiscard]] bool test_branch_bytes(
    const CompiledGrammar::Impl& g,
    const PdaBranch& init_branch,
    std::string_view sv)
{
    PdaBranch cur = init_branch;
    std::vector<PdaBranch> extra;
    for (size_t i = 0; i < sv.size(); ++i) {
        extra.clear();
        if (!step_pda_branch_byte(g, cur, static_cast<uint8_t>(sv[i]), 8, &extra)) {
            return false;
        }
        if (!extra.empty()) {
            // Ambiguous union split: continue remaining suffix with multi-branch set
            std::vector<PdaBranch> multi;
            multi.reserve(1 + extra.size());
            multi.push_back(std::move(cur));
            for (auto& eb : extra) multi.push_back(std::move(eb));
            for (size_t j = i + 1; j < sv.size(); ++j) {
                if (!step_branches_byte(g, multi, static_cast<uint8_t>(sv[j]))) return false;
            }
            return true;
        }
    }
    return true;
}

// Compute the exact 256-bit set of allowed next bytes (and whether whitespace is allowed)
// for a single concrete PdaBranch.
void compute_branch_allowed_first_bytes(
    const CompiledGrammar::Impl& g,
    const PdaBranch& br,
    ByteSet& allowed_nonws,
    bool& allows_ws)
{
    auto probe_single = [&](const PdaBranch& b_in, auto&& self) -> void {
        if (b_in.done || b_in.stack.empty()) {
            allows_ws = true;
            return;
        }
        const Frame& f = b_in.stack.back();
        switch (f.kind) {
            case FrameKind::ValueDispatch: {
                allows_ws = true;
                const SchemaNode& nd = g.nodes[f.node_id];
                switch (nd.kind) {
                    case SchemaNode::Kind::AnyJson:
                        allowed_nonws.set('{');
                        allowed_nonws.set('[');
                        allowed_nonws.set('"');
                        allowed_nonws.set('-');
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        allowed_nonws.set('t');
                        allowed_nonws.set('f');
                        allowed_nonws.set('n');
                        break;
                    case SchemaNode::Kind::Null:    allowed_nonws.set('n'); break;
                    case SchemaNode::Kind::Boolean: allowed_nonws.set('t'); allowed_nonws.set('f'); break;
                    case SchemaNode::Kind::Integer:
                    case SchemaNode::Kind::Number:
                        allowed_nonws.set('-');
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        break;
                    case SchemaNode::Kind::String:  allowed_nonws.set('"'); break;
                    case SchemaNode::Kind::Object:  allowed_nonws.set('{'); break;
                    case SchemaNode::Kind::Array:   allowed_nonws.set('['); break;
                    case SchemaNode::Kind::EnumDfa:
                        allowed_nonws.merge(g.dfas[static_cast<size_t>(nd.enum_dfa_idx)].allowed_bytes[0]);
                        break;
                    case SchemaNode::Kind::Union:
                        for (uint32_t m : nd.union_members) {
                            PdaBranch sub = b_in;
                            sub.stack.back().node_id = m;
                            self(sub, self);
                        }
                        break;
                }
                break;
            }
            case FrameKind::Keyword:
                allowed_nonws.set(static_cast<uint8_t>(kKeywords[f.aux_flag][f.count]));
                break;
            case FrameKind::EnumDfa: {
                const SchemaNode& nd = g.nodes[f.node_id];
                const ByteDfa& dfa = g.dfas[static_cast<size_t>(nd.enum_dfa_idx)];
                allowed_nonws.merge(dfa.allowed_bytes[static_cast<size_t>(f.dfa_or_trie)]);
                if (dfa.is_accepting(f.dfa_or_trie)) {
                    PdaBranch popped = b_in;
                    popped.stack.pop_back();
                    if (popped.stack.empty()) popped.done = true;
                    self(popped, self);
                }
                break;
            }
            case FrameKind::Number: {
                const bool is_int = (f.aux_flag != 0);
                const auto ns = static_cast<NumState>(f.substate);
                switch (ns) {
                    case NumState::AfterMinus:
                    case NumState::Dot:
                    case NumState::ExpSign:
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        break;
                    case NumState::Exp:
                        allowed_nonws.set('+');
                        allowed_nonws.set('-');
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        break;
                    case NumState::Zero:
                        if (!is_int) { allowed_nonws.set('.'); allowed_nonws.set('e'); allowed_nonws.set('E'); }
                        break;
                    case NumState::IntDigits:
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        if (!is_int) { allowed_nonws.set('.'); allowed_nonws.set('e'); allowed_nonws.set('E'); }
                        break;
                    case NumState::FracDigits:
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        allowed_nonws.set('e'); allowed_nonws.set('E');
                        break;
                    case NumState::ExpDigits:
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        break;
                }
                if (is_number_accepting(f.substate)) {
                    PdaBranch popped = b_in;
                    popped.stack.pop_back();
                    if (popped.stack.empty()) popped.done = true;
                    self(popped, self);
                }
                break;
            }
            case FrameKind::String: {
                const auto ss = static_cast<StrState>(f.substate);
                if (ss == StrState::Escape) {
                    for (char c : {'"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'}) {
                        allowed_nonws.set(static_cast<uint8_t>(c));
                    }
                } else if (ss != StrState::Body) {
                    for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                    for (uint8_t d = 'a'; d <= 'f'; ++d) allowed_nonws.set(d);
                    for (uint8_t d = 'A'; d <= 'F'; ++d) allowed_nonws.set(d);
                } else if (f.utf8_rem > 0) {
                    for (int b = 0x80; b <= 0xBF; ++b) allowed_nonws.set(static_cast<uint8_t>(b));
                } else {
                    const SchemaNode& nd = g.nodes[f.node_id];
                    if (nd.kind == SchemaNode::Kind::String && nd.pattern_dfa_idx >= 0) {
                        const ByteDfa& dfa = g.dfas[static_cast<size_t>(nd.pattern_dfa_idx)];
                        allowed_nonws.merge(dfa.allowed_bytes[static_cast<size_t>(f.dfa_or_trie)]);
                        allowed_nonws.set('\\');
                        if (dfa.is_accepting(f.dfa_or_trie) && f.count >= nd.min_len) {
                            allowed_nonws.set('"');
                        }
                    } else {
                        for (int b = 0x20; b < 0x80; ++b) allowed_nonws.set(static_cast<uint8_t>(b));
                        for (int b = 0xC2; b <= 0xF4; ++b) allowed_nonws.set(static_cast<uint8_t>(b));
                    }
                }
                break;
            }
            case FrameKind::Object: {
                const SchemaNode& nd = g.nodes[f.node_id];
                const bool is_generic = (nd.kind == SchemaNode::Kind::AnyJson);
                const auto os = static_cast<ObjState>(f.substate);
                switch (os) {
                    case ObjState::ExpectKeyOrEnd:
                        allows_ws = true;
                        allowed_nonws.set('"');
                        allowed_nonws.set('}');
                        break;
                    case ObjState::ExpectKey:
                        allows_ws = true;
                        allowed_nonws.set('"');
                        break;
                    case ObjState::InSchemaKey: {
                        const KeyTrieNode& tn = nd.key_trie[static_cast<size_t>(f.dfa_or_trie)];
                        const uint64_t allowed_props =
                            (f.aux_flag != 0) ? (nd.required_mask & ~f.seen_mask)
                                              : (nd.all_props_mask & ~f.seen_mask);
                        for (const auto& [ch, nxt] : tn.children) {
                            if ((nd.key_trie[static_cast<size_t>(nxt)].reachable_props_mask & allowed_props) != 0) {
                                allowed_nonws.set(ch);
                            }
                        }
                        if (tn.terminal_prop_idx >= 0 &&
                            ((allowed_props & (1ULL << static_cast<uint32_t>(tn.terminal_prop_idx))) != 0)) {
                            allowed_nonws.set('"');
                        }
                        break;
                    }
                    case ObjState::InAnyKey:
                        if (f.utf8_rem > 0) {
                            for (int b = 0x80; b <= 0xBF; ++b) allowed_nonws.set(static_cast<uint8_t>(b));
                        } else {
                            for (int b = 0x20; b < 0x80; ++b) allowed_nonws.set(static_cast<uint8_t>(b));
                            for (int b = 0xC2; b <= 0xF4; ++b) allowed_nonws.set(static_cast<uint8_t>(b));
                        }
                        break;
                    case ObjState::InAnyKeyEscape:
                        for (char c : {'"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'}) {
                            allowed_nonws.set(static_cast<uint8_t>(c));
                        }
                        break;
                    case ObjState::InAnyKeyHex1:
                    case ObjState::InAnyKeyHex2:
                    case ObjState::InAnyKeyHex3:
                    case ObjState::InAnyKeyHex4:
                        for (uint8_t d = '0'; d <= '9'; ++d) allowed_nonws.set(d);
                        for (uint8_t d = 'a'; d <= 'f'; ++d) allowed_nonws.set(d);
                        for (uint8_t d = 'A'; d <= 'F'; ++d) allowed_nonws.set(d);
                        break;
                    case ObjState::ExpectColon:
                        allows_ws = true;
                        allowed_nonws.set(':');
                        break;
                    case ObjState::ExpectCommaOrEnd:
                        allows_ws = true;
                        allowed_nonws.set(',');
                        allowed_nonws.set('}');
                        break;
                }
                (void)is_generic;
                break;
            }
            case FrameKind::Array: {
                const SchemaNode& nd = g.nodes[f.node_id];
                const bool is_generic = (nd.kind == SchemaNode::Kind::AnyJson);
                const uint32_t item_nid = is_generic ? f.node_id : nd.item_node;
                const auto as = static_cast<ArrState>(f.substate);
                allows_ws = true;
                if (as == ArrState::ExpectElemOrEnd) {
                    allowed_nonws.set(']');
                    PdaBranch sub = b_in;
                    sub.stack.push_back(Frame{.kind = FrameKind::ValueDispatch, .node_id = item_nid});
                    self(sub, self);
                } else if (as == ArrState::ExpectElem) {
                    PdaBranch sub = b_in;
                    sub.stack.push_back(Frame{.kind = FrameKind::ValueDispatch, .node_id = item_nid});
                    self(sub, self);
                } else {
                    allowed_nonws.set(',');
                    allowed_nonws.set(']');
                }
                break;
            }
        }
    };

    probe_single(br, probe_single);
}

// Check if a branch is in an unconstrained (or minLength-only) String/AnyKey body (O(1) bulk bitmask!)
enum class FastStrMode : uint8_t {
    None = 0,
    Unconstrained = 1, // min_len already satisfied, max_len == inf, no pattern
    MinLenPending = 2, // f.count < min_len, max_len == inf, no pattern
};

[[nodiscard]] FastStrMode classify_fast_str_body(
    const CompiledGrammar::Impl& g,
    const PdaBranch& br) noexcept
{
    if (br.done || br.stack.empty()) return FastStrMode::None;
    const Frame& f = br.stack.back();
    if (f.kind == FrameKind::String) {
        if (static_cast<StrState>(f.substate) != StrState::Body || f.utf8_rem != 0) {
            return FastStrMode::None;
        }
        const SchemaNode& nd = g.nodes[f.node_id];
        if (nd.kind == SchemaNode::Kind::String) {
            if (nd.pattern_dfa_idx >= 0 ||
                nd.max_len != std::numeric_limits<uint32_t>::max()) {
                return FastStrMode::None;
            }
            if (f.count < nd.min_len) {
                return FastStrMode::MinLenPending;
            }
        }
        return FastStrMode::Unconstrained;
    }
    if (f.kind == FrameKind::Object &&
        static_cast<ObjState>(f.substate) == ObjState::InAnyKey &&
        f.utf8_rem == 0) {
        const SchemaNode& nd = g.nodes[f.node_id];
        return (nd.kind == SchemaNode::Kind::AnyJson || nd.properties.empty())
                   ? FastStrMode::Unconstrained
                   : FastStrMode::None;
    }
    return FastStrMode::None;
}

// Compute structural cache key (ignores irrelevant char/elem counters so repeated string tokens hit cache!)
[[nodiscard]] uint64_t hash_pda_state(
    const CompiledGrammar::Impl& g,
    const std::vector<PdaBranch>& branches,
    bool terminated) noexcept
{
    uint64_t h = terminated ? 0x9e3779b97f4a7c15ULL : 0x517cc1b727220a95ULL;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(branches.size());
    for (const PdaBranch& br : branches) {
        mix(br.done ? 1ULL : 0ULL);
        mix(br.stack.size());
        for (const Frame& f : br.stack) {
            mix((static_cast<uint64_t>(f.kind) << 24) |
                (static_cast<uint64_t>(f.substate) << 16) |
                (static_cast<uint64_t>(f.utf8_rem) << 8) |
                static_cast<uint64_t>(f.aux_flag));
            mix(f.node_id);
            // Normalize count when max bound is infinite (clamp at min bound once satisfied!)
            uint32_t norm_count = f.count;
            if (f.kind == FrameKind::String) {
                const SchemaNode& nd = g.nodes[f.node_id];
                if (nd.kind != SchemaNode::Kind::String) {
                    norm_count = 0;
                } else if (nd.max_len == std::numeric_limits<uint32_t>::max()) {
                    norm_count = std::min(f.count, nd.min_len);
                }
            } else if (f.kind == FrameKind::Array) {
                const SchemaNode& nd = g.nodes[f.node_id];
                if (nd.kind != SchemaNode::Kind::Array) {
                    norm_count = 0;
                } else if (nd.max_items == std::numeric_limits<uint32_t>::max()) {
                    norm_count = std::min(f.count, nd.min_items);
                }
            }
            mix(norm_count);
            mix(static_cast<uint64_t>(static_cast<uint32_t>(f.dfa_or_trie)));
            mix(f.seen_mask);
            mix(f.matched_prop);
        }
    }
    return h;
}

} // namespace

// -----------------------------------------------------------------------------
// GrammarMatcher::Impl (State + O(1) Push/Pop History + Lock-Free Mask Cache)
// -----------------------------------------------------------------------------
struct GrammarMatcher::Impl {
    struct StateSnapshot {
        std::vector<PdaBranch> branches;
        int32_t regex_state = 0;
        uint32_t whitelist_steps = 0;
        bool terminated = false;
    };

    std::shared_ptr<const CompiledGrammar> grammar;
    StateSnapshot cur;
    std::vector<StateSnapshot> history;

    // Small lock-free direct-mapped bitmask cache (64 slots x 25 KB = 1.6 MB)
    struct CacheSlot {
        uint64_t key = 0;
        bool valid = false;
        std::array<uint64_t, kGrammarBitmaskWords> mask{};
    };
    static constexpr size_t kCacheSlots = 64;
    mutable std::array<CacheSlot, kCacheSlots> mask_cache;

    explicit Impl(std::shared_ptr<const CompiledGrammar> g) : grammar(std::move(g)) {
        reset();
    }

    void reset() {
        history.clear();
        cur = StateSnapshot{};
        const auto& gi = grammar->impl();
        if (gi.mode == CompiledGrammar::Impl::Mode::JsonPda) {
            PdaBranch init;
            init.stack.push_back(Frame{.kind = FrameKind::ValueDispatch, .node_id = gi.root_node});
            cur.branches.push_back(std::move(init));
            expand_unions(gi, cur.branches);
        } else if (gi.mode == CompiledGrammar::Impl::Mode::StandaloneRegex) {
            cur.regex_state = 0;
        } else {
            cur.whitelist_steps = 0;
        }
        cur.terminated = false;
    }

    [[nodiscard]] bool is_accepting() const noexcept {
        if (cur.terminated) return true;
        const auto& gi = grammar->impl();
        switch (gi.mode) {
            case CompiledGrammar::Impl::Mode::JsonPda:
                for (const auto& br : cur.branches) {
                    if (branch_is_accepting(gi, br)) return true;
                }
                return false;
            case CompiledGrammar::Impl::Mode::StandaloneRegex:
                return gi.dfas[0].is_accepting(cur.regex_state);
            case CompiledGrammar::Impl::Mode::TokenWhitelist:
                return cur.whitelist_steps > 0;
        }
        return false;
    }

    void compute_raw_bitmask(std::span<uint64_t> out) const {
        std::fill(out.begin(), out.begin() + kGrammarBitmaskWords, 0ULL);
        const auto& gi = grammar->impl();
        const auto& idx = gi.index->impl();

        if (cur.terminated) {
            return; // Nothing allowed after stop token
        }

        // Mode 1: Explicit Token Whitelist (O(1) memcpy!)
        if (gi.mode == CompiledGrammar::Impl::Mode::TokenWhitelist) {
            if (cur.whitelist_steps == 0 || gi.whitelist_repeat) {
                std::memcpy(out.data(), gi.whitelist_mask.data(),
                            kGrammarBitmaskWords * sizeof(uint64_t));
            }
            if (cur.whitelist_steps > 0) {
                for (TokenId st : gi.stop_tokens) {
                    if (st >= 0 && static_cast<uint32_t>(st) < kGrammarValidVocabSize) {
                        set_bit(out, static_cast<uint32_t>(st));
                    }
                }
            }
            hard_zero_padding(out);
            return;
        }

        // Mode 2: Standalone Byte-Level Regex DFA
        if (gi.mode == CompiledGrammar::Impl::Mode::StandaloneRegex) {
            const uint64_t ckey = 0xDFAE0000ULL ^ static_cast<uint64_t>(cur.regex_state);
            CacheSlot& slot = mask_cache[ckey & (kCacheSlots - 1)];
            if (slot.valid && slot.key == ckey) {
                std::memcpy(out.data(), slot.mask.data(), kGrammarBitmaskWords * sizeof(uint64_t));
                return;
            }

            const ByteDfa& dfa = gi.dfas[0];
            const int32_t q = cur.regex_state;
            if (q >= 0 && static_cast<size_t>(q) < dfa.trans.size()) {
                if (dfa.safe_str_self_loop[static_cast<size_t>(q)]) {
                    or_mask(out, idx.str_safe_complete_mask);
                }
                const ByteSet& ab = dfa.allowed_bytes[static_cast<size_t>(q)];
                for (int b = 0; b < 256; ++b) {
                    if (!ab.test(static_cast<uint8_t>(b))) continue;
                    for (uint32_t tid : idx.tokens_by_first_byte[static_cast<size_t>(b)]) {
                        if ((out[tid >> 6] & (1ULL << (tid & 63u))) != 0) continue;
                        std::string_view sv = idx.token_sv(tid);
                        int32_t s = q;
                        for (unsigned char c : sv) {
                            s = dfa.step(s, c);
                            if (s == kDeadState) break;
                        }
                        if (s != kDeadState) {
                            set_bit(out, tid);
                        }
                    }
                }
                if (dfa.is_accepting(q)) {
                    for (TokenId st : gi.stop_tokens) {
                        if (st >= 0 && static_cast<uint32_t>(st) < kGrammarValidVocabSize) {
                            set_bit(out, static_cast<uint32_t>(st));
                        }
                    }
                }
            }
            hard_zero_padding(out);
            slot.key = ckey;
            slot.valid = true;
            std::memcpy(slot.mask.data(), out.data(), kGrammarBitmaskWords * sizeof(uint64_t));
            return;
        }

        // Mode 3: JSON / JSON Schema PDA
        const uint64_t ckey = hash_pda_state(gi, cur.branches, cur.terminated);
        CacheSlot& slot = mask_cache[ckey & (kCacheSlots - 1)];
        if (slot.valid && slot.key == ckey) {
            std::memcpy(out.data(), slot.mask.data(), kGrammarBitmaskWords * sizeof(uint64_t));
            return;
        }

        for (const PdaBranch& br : cur.branches) {
            const FastStrMode str_mode = classify_fast_str_body(gi, br);
            if (str_mode != FastStrMode::None) {
                // Ultra-fast O(1) bulk bitmask path for JSON string bodies (~175k tokens in ~1.5 us!)
                or_mask(out, idx.str_safe_complete_mask);
                or_mask(out, idx.str_valid_escape_mask);
                or_mask(out, idx.str_trailing_bs_mask);

                if (str_mode == FastStrMode::Unconstrained) {
                    or_mask(out, idx.str_close_only_mask);
                    or_mask(out, idx.str_close_ws_mask);

                    // Probe parent after closing '"' to bulk-OR delimiter close masks
                    PdaBranch after_quote = br;
                    if (step_pda_branch_byte(gi, after_quote, '"')) {
                        auto probe_delim = [&](uint8_t d) {
                            PdaBranch t = after_quote;
                            return step_pda_branch_byte(gi, t, d);
                        };
                        if (probe_delim(',')) or_mask(out, idx.str_close_comma_mask);
                        if (probe_delim(':')) or_mask(out, idx.str_close_colon_mask);
                        if (probe_delim('}')) or_mask(out, idx.str_close_rbrace_mask);
                        if (probe_delim(']')) or_mask(out, idx.str_close_rbracket_mask);
                    }

                    for (uint32_t tid : idx.str_complex_cd_tokens) {
                        if ((out[tid >> 6] & (1ULL << (tid & 63u))) != 0) continue;
                        if (test_branch_bytes(gi, br, idx.token_sv(tid))) {
                            set_bit(out, tid);
                        }
                    }
                } else {
                    // MinLenPending: check only tokens that close the string (~6k tokens)
                    for (uint32_t tid : idx.str_all_close_tokens) {
                        if ((out[tid >> 6] & (1ULL << (tid & 63u))) != 0) continue;
                        if (test_branch_bytes(gi, br, idx.token_sv(tid))) {
                            set_bit(out, tid);
                        }
                    }
                }

                // Check small UTF-8 partial remainder list (~1,500 tokens)
                for (uint32_t tid : idx.str_utf8_partial_tokens) {
                    if ((out[tid >> 6] & (1ULL << (tid & 63u))) != 0) continue;
                    if (test_branch_bytes(gi, br, idx.token_sv(tid))) {
                        set_bit(out, tid);
                    }
                }
            } else {
                // First-byte + first-non-WS-byte pruned token evaluation
                ByteSet allowed_nonws;
                bool allows_ws = false;
                compute_branch_allowed_first_bytes(gi, br, allowed_nonws, allows_ws);

                PdaBranch after_ws_br = br;
                const bool ws_valid = allows_ws && step_pda_branch_byte(gi, after_ws_br, ' ');
                if (ws_valid) {
                    or_mask(out, idx.ws_only_mask);
                }

                std::vector<PdaBranch> extra_after_b;
                for (int b = 0; b < 256; ++b) {
                    if (!allowed_nonws.test(static_cast<uint8_t>(b))) continue;

                    // 1. Direct tokens starting with byte b: pre-step byte b ONCE (expanding Unions!) + 2nd-byte filter
                    PdaBranch after_b = br;
                    extra_after_b.clear();
                    if (step_pda_branch_byte(gi, after_b, static_cast<uint8_t>(b), 8, &extra_after_b)) {
                        ByteSet allowed_b2;
                        bool allows_ws2 = false;
                        compute_branch_allowed_first_bytes(gi, after_b, allowed_b2, allows_ws2);
                        for (const PdaBranch& eb : extra_after_b) {
                            compute_branch_allowed_first_bytes(gi, eb, allowed_b2, allows_ws2);
                        }
                        if (allows_ws2) {
                            allowed_b2.set(' ');
                            allowed_b2.set('\t');
                            allowed_b2.set('\n');
                            allowed_b2.set('\r');
                        }
                        for (uint32_t tid : idx.tokens_by_first_byte[static_cast<size_t>(b)]) {
                            if ((out[tid >> 6] & (1ULL << (tid & 63u))) != 0) continue;
                            std::string_view sv = idx.token_sv(tid);
                            if (sv.size() == 1) {
                                set_bit(out, tid);
                                continue;
                            }
                            if (!allowed_b2.test(static_cast<uint8_t>(sv[1]))) continue;
                            std::string_view tail = sv.substr(1);
                            bool matched = test_branch_bytes(gi, after_b, tail);
                            for (size_t ei = 0; !matched && ei < extra_after_b.size(); ++ei) {
                                matched = test_branch_bytes(gi, extra_after_b[ei], tail);
                            }
                            if (matched) {
                                set_bit(out, tid);
                            }
                        }
                    }

                    // 2. Whitespace-prefixed tokens whose first non-WS byte is b (stepped from after_ws_br!)
                    if (ws_valid && !is_json_ws(static_cast<uint8_t>(b))) {
                        PdaBranch after_ws_b = after_ws_br;
                        extra_after_b.clear();
                        if (step_pda_branch_byte(gi, after_ws_b, static_cast<uint8_t>(b), 8, &extra_after_b)) {
                            ByteSet allowed_ws_b2;
                            bool allows_ws_b2 = false;
                            compute_branch_allowed_first_bytes(gi, after_ws_b, allowed_ws_b2, allows_ws_b2);
                            for (const PdaBranch& eb : extra_after_b) {
                                compute_branch_allowed_first_bytes(gi, eb, allowed_ws_b2, allows_ws_b2);
                            }
                            if (allows_ws_b2) {
                                allowed_ws_b2.set(' ');
                                allowed_ws_b2.set('\t');
                                allowed_ws_b2.set('\n');
                                allowed_ws_b2.set('\r');
                            }
                            for (uint32_t tid : idx.ws_prefixed_by_first_nonws[static_cast<size_t>(b)]) {
                                if ((out[tid >> 6] & (1ULL << (tid & 63u))) != 0) continue;
                                std::string_view sv = idx.token_sv(tid);
                                size_t p = 1;
                                while (p < sv.size() && is_json_ws(static_cast<uint8_t>(sv[p]))) ++p;
                                if (p + 1 == sv.size()) {
                                    set_bit(out, tid);
                                    continue;
                                }
                                if (!allowed_ws_b2.test(static_cast<uint8_t>(sv[p + 1]))) continue;
                                std::string_view tail = sv.substr(p + 1);
                                bool matched = test_branch_bytes(gi, after_ws_b, tail);
                                for (size_t ei = 0; !matched && ei < extra_after_b.size(); ++ei) {
                                    matched = test_branch_bytes(gi, extra_after_b[ei], tail);
                                }
                                if (matched) {
                                    set_bit(out, tid);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Allow stop tokens iff any branch is accepting
        if (is_accepting()) {
            for (TokenId st : gi.stop_tokens) {
                if (st >= 0 && static_cast<uint32_t>(st) < kGrammarValidVocabSize) {
                    set_bit(out, static_cast<uint32_t>(st));
                }
            }
        }

        hard_zero_padding(out);
        slot.key = ckey;
        slot.valid = true;
        std::memcpy(slot.mask.data(), out.data(), kGrammarBitmaskWords * sizeof(uint64_t));
    }
};

// -----------------------------------------------------------------------------
// GrammarMatcher Public Methods
// -----------------------------------------------------------------------------
GrammarMatcher::GrammarMatcher(std::shared_ptr<const CompiledGrammar> grammar)
    : impl_(std::make_unique<Impl>(std::move(grammar))) {}

GrammarMatcher::~GrammarMatcher() = default;
GrammarMatcher::GrammarMatcher(GrammarMatcher&&) noexcept = default;
GrammarMatcher& GrammarMatcher::operator=(GrammarMatcher&&) noexcept = default;

GrammarMaskSummary GrammarMatcher::compute_mask_into(
    std::span<uint64_t> out_bitmask,
    const Top32kTable* top32k) const
{
    GrammarMaskSummary summary;
    if (!impl_ || out_bitmask.size() < kGrammarBitmaskWords) {
        return summary;
    }

    impl_->compute_raw_bitmask(out_bitmask);
    summary.is_terminated = impl_->cur.terminated;

    // Popcount + Mandatory Empty-Intersection Guard (Pillar 3) in one cache-hot pass (~0.4 us)
    uint32_t allowed = 0;
    uint32_t top32k_allowed = 0;
    const bool has_top32k = (top32k != nullptr && top32k->bitmap.size() >= kGrammarBitmaskWords);

    if (has_top32k) {
        const uint64_t* tbm = top32k->bitmap.data();
        for (size_t i = 0; i <= kGrammarLastValidWord; ++i) {
            const uint64_t m = out_bitmask[i];
            allowed += static_cast<uint32_t>(std::popcount(m));
            top32k_allowed += static_cast<uint32_t>(std::popcount(m & tbm[i]));
        }
    } else {
        for (size_t i = 0; i <= kGrammarLastValidWord; ++i) {
            allowed += static_cast<uint32_t>(std::popcount(out_bitmask[i]));
        }
        top32k_allowed = allowed;
    }

    summary.allowed_count = allowed;
    summary.top32k_allowed_count = top32k_allowed;
    summary.bypass_to_full_vocab = has_top32k && (top32k_allowed == 0) && (allowed > 0);
    return summary;
}

GrammarMaskResult GrammarMatcher::compute_mask(const Top32kTable* top32k) const {
    GrammarMaskResult res;
    res.bitmask.resize(kGrammarBitmaskWords, 0ULL);
    GrammarMaskSummary s = compute_mask_into(res.bitmask, top32k);
    res.allowed_count = s.allowed_count;
    res.top32k_allowed_count = s.top32k_allowed_count;
    res.bypass_to_full_vocab = s.bypass_to_full_vocab;
    res.is_terminated = s.is_terminated;
    return res;
}

bool GrammarMatcher::accept_token(TokenId id) {
    if (!impl_ || impl_->cur.terminated) return false;
    if (id < 0 || static_cast<uint32_t>(id) >= kGrammarValidVocabSize) return false;

    const auto& gi = impl_->grammar->impl();

    // Handle stop token
    if (gi.is_stop_token(id)) {
        if (!impl_->is_accepting()) return false;
        impl_->history.push_back(impl_->cur);
        impl_->cur.terminated = true;
        return true;
    }

    // Reject non-stop special tokens in grammar modes except TokenWhitelist
    if (gi.mode == CompiledGrammar::Impl::Mode::TokenWhitelist) {
        const uint32_t uid = static_cast<uint32_t>(id);
        const bool in_wl = ((gi.whitelist_mask[uid >> 6] & (1ULL << (uid & 63u))) != 0);
        if (!in_wl) return false;
        if (impl_->cur.whitelist_steps > 0 && !gi.whitelist_repeat) return false;
        impl_->history.push_back(impl_->cur);
        ++impl_->cur.whitelist_steps;
        return true;
    }

    if (static_cast<uint32_t>(id) >= ModelConfig::real_bpe_vocab_size) {
        return false;
    }

    std::string_view sv = gi.index->impl().token_sv(static_cast<uint32_t>(id));
    return accept_bytes(sv);
}

bool GrammarMatcher::accept_bytes(std::string_view bytes) {
    if (!impl_ || impl_->cur.terminated) return false;
    const auto& gi = impl_->grammar->impl();

    if (gi.mode == CompiledGrammar::Impl::Mode::StandaloneRegex) {
        int32_t s = impl_->cur.regex_state;
        const ByteDfa& dfa = gi.dfas[0];
        for (unsigned char c : bytes) {
            s = dfa.step(s, c);
            if (s == kDeadState) return false;
        }
        impl_->history.push_back(impl_->cur);
        impl_->cur.regex_state = s;
        return true;
    }

    if (gi.mode == CompiledGrammar::Impl::Mode::JsonPda) {
        std::vector<PdaBranch> next_branches = impl_->cur.branches;
        for (unsigned char c : bytes) {
            if (!step_branches_byte(gi, next_branches, c)) {
                return false;
            }
        }
        impl_->history.push_back(impl_->cur);
        impl_->cur.branches = std::move(next_branches);
        return true;
    }

    return false;
}

bool GrammarMatcher::rollback(size_t num_tokens) {
    if (!impl_ || num_tokens > impl_->history.size()) return false;
    if (num_tokens == 0) return true;
    const size_t target = impl_->history.size() - num_tokens;
    impl_->cur = std::move(impl_->history[target]);
    impl_->history.resize(target);
    return true;
}

size_t GrammarMatcher::checkpoint() const noexcept {
    return impl_ ? impl_->history.size() : 0;
}

bool GrammarMatcher::restore(size_t checkpoint_depth) {
    if (!impl_ || checkpoint_depth > impl_->history.size()) return false;
    return rollback(impl_->history.size() - checkpoint_depth);
}

void GrammarMatcher::reset() {
    if (impl_) impl_->reset();
}

bool GrammarMatcher::is_terminated() const noexcept {
    return impl_ && impl_->cur.terminated;
}

bool GrammarMatcher::is_accepting() const noexcept {
    return impl_ && impl_->is_accepting();
}

size_t GrammarMatcher::step_count() const noexcept {
    return impl_ ? impl_->history.size() : 0;
}

// -----------------------------------------------------------------------------
// Crash-Free Logit Masking Utilities (Zero softmax(-inf) = NaN)
// -----------------------------------------------------------------------------
void apply_full_vocab_mask(
    std::span<float> logits,
    std::span<const uint64_t> bitmask) noexcept
{
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t valid_n = std::min<size_t>(logits.size(), kGrammarValidVocabSize);

    for (size_t id = 0; id < valid_n; ++id) {
        const size_t w = id >> 6;
        const uint64_t bit = 1ULL << (id & 63u);
        if (w >= bitmask.size() || (bitmask[w] & bit) == 0) {
            logits[id] = neg_inf;
        }
    }
    // Always hard-mask unmapped checkpoint padding [200,058 .. 201,023] and kernel pad [201,024 .. 201,087]
    for (size_t id = valid_n; id < logits.size(); ++id) {
        logits[id] = neg_inf;
    }
}

bool apply_top32k_mask_safe(
    std::span<float> top32k_logits,
    const GrammarMaskResult& mask,
    const Top32kTable& top32k) noexcept
{
    // Mandatory Empty-Intersection Guard: NEVER mask all Top-32k logits to -inf!
    if (mask.bypass_to_full_vocab || mask.top32k_allowed_count == 0 ||
        top32k_logits.size() < Top32kTable::kSize) {
        return false;
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (uint32_t c = 0; c < Top32kTable::kSize; ++c) {
        const TokenId full_id = static_cast<TokenId>(top32k.compact_to_full[c]);
        if (!mask.is_allowed(full_id)) {
            top32k_logits[c] = neg_inf;
        }
    }
    return true;
}

} // namespace octoling
