// Reference: (model metadata):model.vocab
// Reference: (model metadata):decoder
//
// Starting-point tokenizer implementation emitted by PortTokenizer. Iterates
// per the contract; agent extends as needed. The decoder_chain below is baked
// from (model metadata)::decoder_chain at scaffold-emit time
// and covers ByteLevel, Metaspace, Replace, Strip, ByteFallback, and Fuse —
// the most common HuggingFace decoder steps. Add cases below if the contract
// emits a step type not handled here.

#include "tokenizer.h"
#include "unicode_ranges.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// ── Step record baked from contract.decoder_chain ─────────────────────────
struct DecoderStep {
    std::string type;
    std::string from;
    std::string to;
    std::string replacement;
};

static const std::vector<DecoderStep> kDecoderChain = {
    DecoderStep{ /*type=*/"ByteLevel", /*from=*/"", /*to=*/"", /*replacement=*/"" },
};

// IMPORTANT: This list came from an early contract snapshot and was far too aggressive.
// Skipping hundreds of token IDs can easily produce "empty_generated" even when the
// sampler is producing tokens (they decode to nothing).
// Keep only the true special/control tokens here.
// For this model we must be extremely conservative: skipping IDs can easily
// turn real tokens into empty output (Evaluate: empty_generated) even though
// the sampler is producing non-EOS tokens.
//
// Keep this empty unless you have *confirmed* specific IDs are control tokens
// that should never be rendered.
//
// LFM2.5 tokenizer special tokens (confirmed via (model metadata)::added_tokens):
//   id 1 = <|startoftext|>  (BOS) — skip in decode (round-trip would render literally)
//   id 2 = <|endoftext|>    (EOS) — same
//   id 0 = <|pad|>          (PAD) — same
// Without this skip set, tokenizer.decode([1, 1098, ...]) returns
// "<|startoftext|>The teacher worked..." rather than the expected
// "The teacher worked..." — breaks user-facing streaming output.
static const std::unordered_set<int32_t> kSkipOnDecodeIds = { 0, 1, 2 };

// ── Stream-helper: read a little-endian uint32 ────────────────────────────
static bool read_u32_le(std::ifstream& in, uint32_t& v) {
    unsigned char b[4];
    in.read(reinterpret_cast<char*>(b), 4);
    if (!in) return false;
    v = static_cast<uint32_t>(b[0])
      | (static_cast<uint32_t>(b[1]) << 8)
      | (static_cast<uint32_t>(b[2]) << 16)
      | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

// ── ByteLevel decoder map (HuggingFace bytes_to_unicode inverted) ─────────
// HF maps each byte 0..255 to a unique Unicode code point so that all bytes
// can round-trip through string handling. To decode, we reverse: each Unicode
// codepoint in the chain output maps back to a byte. This is the standard
// GPT-2 / RoBERTa / Llama-BPE table.
static const std::unordered_map<uint32_t, uint8_t>& bytelevel_unicode_to_byte() {
    static const std::unordered_map<uint32_t, uint8_t> kMap = []() {
        std::unordered_map<uint32_t, uint8_t> m;
        // Bytes that are printable ASCII in HF's table map to themselves.
        std::vector<int> bs;
        for (int b = 33; b <= 126; b++) bs.push_back(b);
        for (int b = 161; b <= 172; b++) bs.push_back(b);
        for (int b = 174; b <= 255; b++) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                n++;
            }
        }
        for (size_t i = 0; i < bs.size(); i++) {
            m[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
        return m;
    }();
    return kMap;
}

// Decode a UTF-8 string into a sequence of Unicode codepoints.
static std::vector<uint32_t> utf8_to_codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else { i++; continue; }
        if (i + len > s.size()) break;
        for (size_t k = 1; k < len; k++) {
            unsigned char cc = static_cast<unsigned char>(s[i + k]);
            cp = (cp << 6) | (cc & 0x3F);
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

// Apply HuggingFace ByteLevel decode: codepoint sequence → byte sequence string.
static std::string apply_bytelevel(const std::string& concatenated) {
    const auto& m = bytelevel_unicode_to_byte();
    std::vector<uint32_t> cps = utf8_to_codepoints(concatenated);
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        auto it = m.find(cp);
        if (it != m.end()) out.push_back(static_cast<char>(it->second));
        // Otherwise drop the codepoint silently — keeps output ASCII-clean
        // when the chain is misconfigured. Agent should diagnose if needed.
    }
    return out;
}

// Encode a UTF-8 string back to bytes (round-trip helper).
static std::string codepoints_to_utf8(const std::vector<uint32_t>& cps) {
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

// HuggingFace bytes_to_unicode (forward direction). Matches GPT-2 / RoBERTa /
// Llama-BPE byte-level encoders. Used by encode() to remap raw bytes (spaces,
// non-printable, non-ASCII) into the unique unicode codepoints that the
// vocab keys are stored as.
static const std::vector<uint32_t>& bytelevel_byte_to_unicode() {
    static const std::vector<uint32_t> kMap = []() {
        std::vector<uint32_t> m(256, 0);
        std::vector<int> bs;
        for (int b = 33; b <= 126; b++) bs.push_back(b);
        for (int b = 161; b <= 172; b++) bs.push_back(b);
        for (int b = 174; b <= 255; b++) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                n++;
            }
        }
        for (size_t i = 0; i < bs.size(); i++) {
            m[static_cast<size_t>(bs[i])] = static_cast<uint32_t>(cs[i]);
        }
        return m;
    }();
    return kMap;
}

// Apply ByteLevel encode: byte sequence → unicode-codepoint UTF-8 string.
// Inverse of apply_bytelevel(). Raw spaces become "Ġ" (U+0120), etc.
static std::string bytelevel_encode_bytes(const std::string& s) {
    const auto& b2u = bytelevel_byte_to_unicode();
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    for (unsigned char c : s) cps.push_back(b2u[static_cast<size_t>(c)]);
    return codepoints_to_utf8(cps);
}

// Apply Metaspace decode: replace each occurrence of the replacement token
// (typically "▁", U+2581) with a space. Emitted by SentencePiece-family
// tokenizers (LLaMA, T5, etc.).
static std::string apply_metaspace(const std::string& s, const std::string& replacement) {
    if (replacement.empty()) return s;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, replacement.size(), replacement) == 0) {
            out.push_back(' ');
            i += replacement.size();
        } else {
            out.push_back(s[i]);
            i++;
        }
    }
    return out;
}

// Apply Replace decode: simple string replacement.
static std::string apply_replace(const std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, from.size(), from) == 0) {
            out.append(to);
            i += from.size();
        } else {
            out.push_back(s[i]);
            i++;
        }
    }
    return out;
}

// Apply Strip decode: trim whitespace from one or both sides.
static std::string apply_strip(const std::string& s, const std::string& direction) {
    auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    size_t start = 0, end = s.size();
    if (direction != "right") {
        while (start < end && is_ws(static_cast<unsigned char>(s[start]))) start++;
    }
    if (direction != "left") {
        while (end > start && is_ws(static_cast<unsigned char>(s[end - 1]))) end--;
    }
    return s.substr(start, end - start);
}

// Apply ByteFallback decode: replace each occurrence of "<0xHH>" with the byte HH.
static std::string apply_byte_fallback(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (i + 6 <= s.size() && s[i] == '<' && s[i + 1] == '0' && s[i + 2] == 'x' && s[i + 5] == '>') {
            char h1 = s[i + 3], h2 = s[i + 4];
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                return -1;
            };
            int v1 = hex(h1), v2 = hex(h2);
            if (v1 >= 0 && v2 >= 0) {
                out.push_back(static_cast<char>((v1 << 4) | v2));
                i += 6;
                continue;
            }
        }
        out.push_back(s[i]);
        i++;
    }
    return out;
}

static std::string apply_decoder_chain(const std::string& concatenated) {
    std::string s = concatenated;
    for (const auto& step : kDecoderChain) {
        if (step.type == "ByteLevel") {
            s = apply_bytelevel(s);
        } else if (step.type == "Metaspace") {
            s = apply_metaspace(s, step.replacement);
        } else if (step.type == "Replace") {
            s = apply_replace(s, step.from, step.to);
        } else if (step.type == "Strip") {
            // step.from used as direction by some HF dumps; fallback to "both".
            s = apply_strip(s, step.from);
        } else if (step.type == "ByteFallback") {
            s = apply_byte_fallback(s);
        } else if (step.type == "Fuse") {
            // No-op for plain string concatenation.
        }
        // Unknown step types fall through. Add a case above if your contract
        // emits a step type not handled here.
    }
    return s;
}

template <size_t N>
static bool in_ranges(const uint32_t (&r)[N][2], uint32_t c) {
    size_t lo = 0, hi = N;
    while (lo < hi) { const size_t m = (lo + hi) / 2; if (r[m][1] < c) lo = m + 1; else hi = m; }
    return lo < N && r[lo][0] <= c;
}
static bool is_letter(uint32_t c) { return c < 0x80 ? (c | 32) >= 'a' && (c | 32) <= 'z' : in_ranges(kLetters, c); }
static bool is_number(uint32_t c) { return c < 0x80 ? c >= '0' && c <= '9' : in_ranges(kNumbers, c); }
static bool is_space(uint32_t c) {
    return c == ' ' || (c >= 0x09 && c <= 0x0D) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static uint64_t pair_key(int32_t a, int32_t b) { return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b); }

// Merge rules of a tokenizer.json: "merges": [["a", "b"], ...]. Empty if the file is missing, is not in this
// form, or does not have exactly the number of rules of the LFM2.5 tokenizer.
static std::vector<std::pair<std::string, std::string>> merges_from_json(const std::string& path) {
    constexpr size_t kRules = 63683;
    std::vector<std::pair<std::string, std::string>> rules;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return rules;
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || bytes > (32 << 20)) return rules;
    std::string j(static_cast<size_t>(bytes), '\0');
    in.seekg(0);
    if (!in.read(&j[0], bytes)) return rules;
    size_t p = 0;
    auto next = [&]() -> char {  // the next character that is not white space
        while (p < j.size() && (j[p] == ' ' || j[p] == '\n' || j[p] == '\r' || j[p] == '\t')) p++;
        return p < j.size() ? j[p] : '\0';
    };
    auto take = [&](char c) { if (next() != c) return false; p++; return true; };
    auto text = [&](std::string& s) {
        if (!take('"')) return false;
        while (p < j.size() && j[p] != '"') {
            if (j[p] != '\\') { s.push_back(j[p++]); continue; }
            if (p + 1 >= j.size()) return false;
            const char e = j[p + 1];
            if (e != '"' && e != '\\' && e != '/') return false;  // the only ones in this file
            s.push_back(e); p += 2;
        }
        return p++ < j.size();
    };
    // "merges" is also a word of the vocabulary, there it is followed by a number.
    static const std::string key = "\"merges\"";
    bool found = false;
    for (size_t at = 0; !found && (at = j.find(key, at)) != std::string::npos; at += key.size()) {
        p = at + key.size();
        found = take(':') && take('[');
    }
    if (!found) return rules;
    rules.reserve(kRules);
    do {
        std::string a, b;
        if (!take('[') || !text(a) || !take(',') || !text(b) || !take(']')) return {};
        rules.emplace_back(std::move(a), std::move(b));
    } while (take(','));
    if (!take(']') || rules.size() != kRules) rules.clear();
    return rules;
}

}  // namespace

bool Tokenizer::load(const std::string& vocab_path) {
    std::ifstream in(vocab_path, std::ios::binary);
    if (!in) return false;

    uint32_t vocab_count = 0, merges_count = 0;
    if (!read_u32_le(in, vocab_count) || !read_u32_le(in, merges_count)) return false;

    id_to_token_.assign(vocab_count, std::string());
    token_to_id_.clear();
    token_to_id_.reserve(vocab_count);

    for (uint32_t k = 0; k < vocab_count; k++) {
        uint32_t id = 0, byte_len = 0;
        if (!read_u32_le(in, id)) return false;
        if (!read_u32_le(in, byte_len)) return false;
        std::string tok(byte_len, '\0');
        if (byte_len > 0) {
            in.read(&tok[0], byte_len);
            if (!in) return false;
        }
        if (id >= id_to_token_.size()) {
            id_to_token_.resize(id + 1, std::string());
        }
        id_to_token_[id] = tok;
        token_to_id_[tok] = static_cast<int32_t>(id);
    }

    merges_.clear();
    std::vector<std::pair<std::string, std::string>> rules;
    rules.reserve(merges_count);
    for (uint32_t k = 0; k < merges_count; k++) {
        uint32_t a_len = 0, b_len = 0;
        if (!read_u32_le(in, a_len)) return false;
        std::string a(a_len, '\0');
        if (a_len > 0) { in.read(&a[0], a_len); if (!in) return false; }
        if (!read_u32_le(in, b_len)) return false;
        std::string b(b_len, '\0');
        if (b_len > 0) { in.read(&b[0], b_len); if (!in) return false; }
        rules.emplace_back(std::move(a), std::move(b));
    }
    if (rules.empty()) {  // the 350M file has none, its tokenizer.json next to it does
        const size_t slash = vocab_path.find_last_of('/');
        rules = merges_from_json((slash == std::string::npos ? "" : vocab_path.substr(0, slash + 1)) + "tokenizer.json");
    }
    set_merges(rules);

    bos_id_ = 2;
    eos_id_ = 2;
    pad_id_ = 2;
    return true;
}

// Turns the merge rules (token text) into a lookup by id pair. Without rules, or if one of them does not
// fit the vocabulary, merges_ stays empty and encode() falls back to the longest match.
void Tokenizer::set_merges(const std::vector<std::pair<std::string, std::string>>& rules) {
    merges_.clear();
    if (rules.empty()) return;
    const auto& b2u = bytelevel_byte_to_unicode();
    for (int b = 0; b < 256; b++) {
        auto it = token_to_id_.find(codepoints_to_utf8({b2u[b]}));
        if (it == token_to_id_.end()) return;
        byte_id_[b] = it->second;
    }
    merges_.reserve(rules.size());
    for (size_t k = 0; k < rules.size(); k++) {
        const auto a = token_to_id_.find(rules[k].first), b = token_to_id_.find(rules[k].second);
        const auto ab = token_to_id_.find(rules[k].first + rules[k].second);
        if (a == token_to_id_.end() || b == token_to_id_.end() || ab == token_to_id_.end()) { merges_.clear(); return; }
        merges_.emplace(pair_key(a->second, b->second), Merge{static_cast<int32_t>(k), ab->second});
    }
    // Added tokens: found in the text before anything else. All have the form <|name|>, except these.
    specials_.clear();
    for (size_t id = 0; id < id_to_token_.size(); id++) {
        const std::string& s = id_to_token_[id];
        const bool named = s.size() > 4 && s.compare(0, 2, "<|") == 0 && s.compare(s.size() - 2, 2, "|>") == 0;
        if ((named && s != "<|reserved_4|>" && s != "<|reserved_5|>") || s == "<image>" || s == "Mathias" || s == "python")
            specials_.push_back({s, static_cast<int32_t>(id)});
    }
    specials_.push_back({"<think>", 64400});   // not in the vocabulary part of the file
    specials_.push_back({"</think>", 64401});
}

// One piece of the pre-tokenizer: start from its bytes and apply the merge with the lowest rank (the
// leftmost one if there are several) until none fits.
void Tokenizer::encode_piece(const char* s, size_t n, std::vector<int32_t>& out) const {
    struct Sym { int32_t id; int prev, next; };
    struct Cand { int32_t rank; int pos; int32_t left, right, id; };
    auto later = [](const Cand& a, const Cand& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };
    std::priority_queue<Cand, std::vector<Cand>, decltype(later)> q(later);
    std::vector<Sym> sym(n);
    for (size_t i = 0; i < n; i++)
        sym[i] = {byte_id_[static_cast<unsigned char>(s[i])], static_cast<int>(i) - 1, i + 1 < n ? static_cast<int>(i) + 1 : -1};
    auto offer = [&](int l) {
        if (l < 0 || sym[l].next < 0) return;
        const int32_t a = sym[l].id, b = sym[sym[l].next].id;
        auto it = merges_.find(pair_key(a, b));
        if (it != merges_.end()) q.push({it->second.rank, l, a, b, it->second.id});
    };
    for (size_t i = 0; i + 1 < n; i++) offer(static_cast<int>(i));
    while (!q.empty()) {
        const Cand c = q.top(); q.pop();
        Sym& l = sym[c.pos];
        if (l.id != c.left || l.next < 0 || sym[l.next].id != c.right) continue;  // already merged away
        Sym& r = sym[l.next];
        r.id = -1;
        l.id = c.id; l.next = r.next;
        if (l.next >= 0) sym[l.next].prev = c.pos;
        offer(l.prev);
        offer(c.pos);
    }
    for (int i = n ? 0 : -1; i >= 0; i = sym[i].next) out.push_back(sym[i].id);
}

// The pre-tokenizer of tokenizer.json, then the merges on every piece:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void Tokenizer::encode_plain(const std::string& t, std::vector<int32_t>& out) const {
    enum : uint8_t { OTHER, LETTER, NUMBER, SPACE, NEWLINE };
    std::vector<uint32_t> cp, at;
    std::vector<uint8_t> k;
    cp.reserve(t.size()); at.reserve(t.size() + 1); k.reserve(t.size());
    for (size_t i = 0; i < t.size();) {
        const unsigned char c = t[i];
        size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        uint32_t u = len == 1 ? c : c & (0x7F >> len);
        if (i + len > t.size()) len = 1, u = 0xFFFD;
        for (size_t j = 1; j < len; j++) u = (u << 6) | (static_cast<unsigned char>(t[i + j]) & 0x3F);
        if (len == 1 && c >= 0x80) u = 0xFFFD;
        cp.push_back(u); at.push_back(static_cast<uint32_t>(i)); k.push_back(
            u == '\n' || u == '\r' ? NEWLINE : is_space(u) ? SPACE : is_letter(u) ? LETTER : is_number(u) ? NUMBER : OTHER);
        i += len;
    }
    at.push_back(static_cast<uint32_t>(t.size()));
    const size_t N = cp.size();
    auto low = [&](size_t i) -> uint32_t { return i >= N ? 0 : cp[i] == 0x17F ? 's' : cp[i] < 0x80 ? cp[i] | 32 : 0; };
    for (size_t p = 0, e; p < N; p = e) {
        e = p;
        if (cp[p] == '\'') {
            const uint32_t a = low(p + 1), b = low(p + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') e = p + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = p + 3;
        }
        if (e == p) {
            size_t q = p;
            if ((k[p] == OTHER || k[p] == SPACE) && p + 1 < N && k[p + 1] == LETTER) q++;
            if (k[q] == LETTER) { for (e = q; e < N && k[e] == LETTER;) e++; }
        }
        if (e == p && k[p] == NUMBER) while (e < N && e < p + 3 && k[e] == NUMBER) e++;
        if (e == p) {
            size_t q = p + (cp[p] == ' ' && p + 1 < N && k[p + 1] == OTHER);
            if (k[q] == OTHER) {
                for (e = q; e < N && k[e] == OTHER;) e++;
                while (e < N && k[e] == NEWLINE) e++;
            }
        }
        if (e == p) {  // white space: up to its last line break, else leave one for the next word
            size_t end = p, nl = p;
            for (; end < N && (k[end] == SPACE || k[end] == NEWLINE); end++) if (k[end] == NEWLINE) nl = end + 1;
            e = nl > p ? nl : end == N || end == p + 1 ? end : end - 1;
        }
        encode_piece(t.data() + at[p], at[e] - at[p], out);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    // LFM2.5 tokenizer has add_prefix_space=true and a TemplateProcessing
    // post-processor that prepends <|startoftext|> (id=1) to single sequences.
    // Without these, the model receives a non-canonical prompt and decoding
    // collapses into repetitive token loops within ~10 tokens.
    //
    // In chat mode (add_bos=false) we skip BOTH: the ChatML scaffold supplies a
    // single BOS up front as a raw id, and role text follows a special token
    // (<|im_start|>) with no leading space — so a per-segment prefix space here
    // would inject spurious Ġ tokens into the template.
    const std::string t = add_bos ? (" " + text) : text;
    std::vector<int32_t> out;
    if (add_bos) out.push_back(1);  // <|startoftext|> BOS
    if (merges_.empty()) { encode_longest_match(t, out); return out; }
    size_t done = 0;
    for (size_t i = 0; i < t.size();) {
        const Special* hit = nullptr;
        if (t[i] == '<' || t[i] == 'M' || t[i] == 'p')
            for (const auto& s : specials_)
                if (t.compare(i, s.text.size(), s.text) == 0 && (!hit || s.text.size() > hit->text.size())) hit = &s;
        if (!hit) { i++; continue; }
        encode_plain(t.substr(done, i - done), out);
        out.push_back(hit->id);
        i = done = i + hit->text.size();
    }
    encode_plain(t.substr(done), out);
    return out;
}

// Greedy longest match, only when there are no merge rules. It splits some words differently
// from the tokenizer the model was trained with ("Dam|e" instead of "D|ame").
void Tokenizer::encode_longest_match(const std::string& text, std::vector<int32_t>& out) const {
    const std::string encoded = bytelevel_encode_bytes(text);
    size_t i = 0;
    while (i < encoded.size()) {
        size_t best_len = 0;
        int32_t best_id = -1;
        for (size_t span = std::min<size_t>(encoded.size() - i, 32); span >= 1; span--) {
            auto it = token_to_id_.find(encoded.substr(i, span));
            if (it != token_to_id_.end()) {
                best_len = span;
                best_id = it->second;
                break;
            }
        }
        if (best_id < 0) { i++; continue; }  // unknown byte: no token
        out.push_back(best_id);
        i += best_len;
    }
}

std::string Tokenizer::decode(const std::vector<int32_t>& token_ids) const {
    std::string concatenated;
    concatenated.reserve(token_ids.size() * 4);
    for (int32_t id : token_ids) {
        if (kSkipOnDecodeIds.find(id) != kSkipOnDecodeIds.end()) continue;
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
        concatenated.append(id_to_token_[static_cast<size_t>(id)]);
    }
    return apply_decoder_chain(concatenated);
}
