// Byte-level BPE as Hugging Face tokenizers runs it: added tokens first, then the pre-tokenizer of
// tokenizer.json cuts the text into pieces, then the merge rules join the bytes of every piece,
// lowest rank first. Only tokenizer.cpp includes this file.
#pragma once
#include "unicode_ranges.h"

#include <cstdint>
#include <fstream>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bpe {

// The pre-tokenizer regex of each model family.
enum class Split {
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    kDigits3,
    // The same with \p{N} (one digit per piece): Qwen2.
    kDigits1,
    // Digits(individual_digits) and then the GPT-2 regex of ByteLevel(use_regex):
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+   (SmolLM2, SmolVLM)
    kGpt2Digits,
};

struct Special { const char* text; int32_t id; };

template <size_t N>
inline bool in_ranges(const uint32_t (&r)[N][2], uint32_t c) {
    size_t lo = 0, hi = N;
    while (lo < hi) { const size_t m = (lo + hi) / 2; if (r[m][1] < c) lo = m + 1; else hi = m; }
    return lo < N && r[lo][0] <= c;
}
inline bool is_letter(uint32_t c) { return c < 0x80 ? (c | 32) >= 'a' && (c | 32) <= 'z' : in_ranges(kLetters, c); }
inline bool is_number(uint32_t c) { return c < 0x80 ? c >= '0' && c <= '9' : in_ranges(kNumbers, c); }
inline bool is_space(uint32_t c) {
    return c == ' ' || (c >= 0x09 && c <= 0x0D) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
inline uint64_t pair_key(int32_t a, int32_t b) { return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b); }

inline std::string utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s.push_back(static_cast<char>(cp));
    else if (cp < 0x800) { s.push_back(static_cast<char>(0xC0 | (cp >> 6))); s.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
    else { s.push_back(static_cast<char>(0xE0 | (cp >> 12))); s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); s.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
    return s;
}

// The character GPT-2 byte-level BPE writes for each byte ("Ġ" for a space).
inline uint32_t byte_char(int b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) return static_cast<uint32_t>(b);
    int n = 0;
    for (int x = 0; x < b; x++) if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255))) n++;
    return static_cast<uint32_t>(256 + n);
}

// Merge rules of a tokenizer.json, "merges": [["a", "b"], ...] or ["a b", ...]. Empty if the file is missing,
// is not in this form, or does not have exactly `count` rules.
inline std::vector<std::pair<std::string, std::string>> merges_from_json(const std::string& path, size_t count) {
    std::vector<std::pair<std::string, std::string>> rules;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return rules;
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || bytes > (64 << 20)) return rules;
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
            if (e != '"' && e != '\\' && e != '/') return false;  // the only ones in these files
            s.push_back(e); p += 2;
        }
        return p++ < j.size();
    };
    // "merges" can also be a word of the vocabulary, there it is followed by a number.
    static const std::string key = "\"merges\"";
    bool found = false;
    for (size_t at = 0; !found && (at = j.find(key, at)) != std::string::npos; at += key.size()) {
        p = at + key.size();
        found = take(':') && take('[');
    }
    if (!found) return rules;
    rules.reserve(count);
    const bool pairs = next() == '[';
    do {
        std::string a, b;
        if (pairs) {
            if (!take('[') || !text(a) || !take(',') || !text(b) || !take(']')) return {};
        } else {
            std::string ab;
            if (!text(ab)) return {};
            const size_t sp = ab.find(' ', 1);
            if (sp == std::string::npos) return {};
            a = ab.substr(0, sp); b = ab.substr(sp + 1);
        }
        rules.emplace_back(std::move(a), std::move(b));
    } while (take(','));
    if (!take(']') || rules.size() != count) rules.clear();
    return rules;
}

class Encoder {
public:
    // False (and the encoder stays off) if a byte, a rule or a merged token is not in the vocabulary.
    bool build(const std::unordered_map<std::string, int32_t>& token_to_id,
               const std::vector<std::pair<std::string, std::string>>& rules,
               const Special* specials, size_t n_specials, Split split) {
        merges_.clear();
        specials_.clear();
        if (rules.empty()) return false;
        int known = 0;
        for (int b = 0; b < 256; b++) {  // SmolLM2 has none for some bytes that UTF-8 text never or hardly has
            auto it = token_to_id.find(utf8(byte_char(b)));
            byte_id_[b] = it == token_to_id.end() ? -1 : it->second;
            known += it != token_to_id.end();
        }
        if (known < 128) return false;
        merges_.reserve(rules.size());
        for (size_t k = 0; k < rules.size(); k++) {
            const auto a = token_to_id.find(rules[k].first), b = token_to_id.find(rules[k].second);
            const auto ab = token_to_id.find(rules[k].first + rules[k].second);
            if (a == token_to_id.end() || b == token_to_id.end() || ab == token_to_id.end()) { merges_.clear(); return false; }
            merges_.emplace(pair_key(a->second, b->second), Merge{static_cast<int32_t>(k), ab->second});
        }
        for (size_t i = 0; i < n_specials; i++) {
            specials_.push_back({specials[i].text, specials[i].id});
            first_[static_cast<unsigned char>(specials[i].text[0])] = true;
        }
        split_ = split;
        return true;
    }
    bool ready() const { return !merges_.empty(); }

    void encode(const std::string& t, std::vector<int32_t>& out) const {
        size_t done = 0;
        for (size_t i = 0; i < t.size();) {
            const SpecialText* hit = nullptr;
            if (first_[static_cast<unsigned char>(t[i])])
                for (const auto& s : specials_)
                    if (t.compare(i, s.text.size(), s.text) == 0 && (!hit || s.text.size() > hit->text.size())) hit = &s;
            if (!hit) { i++; continue; }
            plain(t.substr(done, i - done), out);
            out.push_back(hit->id);
            i = done = i + hit->text.size();
        }
        plain(t.substr(done), out);
    }

private:
    struct Merge { int32_t rank, id; };
    struct SpecialText { std::string text; int32_t id; };
    std::unordered_map<uint64_t, Merge> merges_;
    int32_t byte_id_[256] = {};
    std::vector<SpecialText> specials_;
    bool first_[256] = {};
    Split split_ = Split::kDigits3;

    // One piece: start from its bytes and apply the merge with the lowest rank (the leftmost one if there
    // are several) until none fits. A byte without a token is left out, as Hugging Face does without <unk>.
    void piece(const char* s, size_t len, std::vector<int32_t>& out) const {
        struct Sym { int32_t id; int prev, next; };
        struct Cand { int32_t rank; int pos; int32_t left, right, id; };
        auto later = [](const Cand& a, const Cand& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };
        std::priority_queue<Cand, std::vector<Cand>, decltype(later)> q(later);
        std::vector<Sym> sym;
        sym.reserve(len);
        for (size_t i = 0; i < len; i++) {
            const int32_t id = byte_id_[static_cast<unsigned char>(s[i])];
            if (id >= 0) sym.push_back({id, static_cast<int>(sym.size()) - 1, static_cast<int>(sym.size()) + 1});
        }
        const size_t n = sym.size();
        if (n == 0) return;
        sym.back().next = -1;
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
        for (int i = 0; i >= 0; i = sym[i].next) out.push_back(sym[i].id);
    }

    // The pre-tokenizer (see Split), then the merges on every piece.
    void plain(const std::string& t, std::vector<int32_t>& out) const {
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
        auto emit = [&](size_t p, size_t e) { piece(t.data() + at[p], at[e] - at[p], out); };

        if (split_ == Split::kGpt2Digits) {
            // Every digit is a piece of its own; the GPT-2 regex runs on the text between them.
            auto lower = [&](size_t i) -> uint32_t { return i >= N ? 0 : cp[i]; };
            auto is_ws = [&](size_t i) { return k[i] == SPACE || k[i] == NEWLINE; };
            for (size_t s = 0; s < N;) {
                if (k[s] == NUMBER) { emit(s, s + 1); s++; continue; }
                size_t end = s;
                while (end < N && k[end] != NUMBER) end++;
                for (size_t p = s, e; p < end; p = e) {
                    e = p;
                    if (cp[p] == '\'') {
                        const uint32_t a = lower(p + 1), b = p + 2 < end ? lower(p + 2) : 0;
                        if (p + 1 < end && (a == 's' || a == 't' || a == 'm' || a == 'd')) e = p + 2;
                        else if (p + 2 < end && ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))) e = p + 3;
                    }
                    const size_t q = p + (cp[p] == ' ' && p + 1 < end && !is_ws(p + 1));
                    if (e == p && k[q] == LETTER) for (e = q; e < end && k[e] == LETTER;) e++;
                    if (e == p && k[q] == OTHER) for (e = q; e < end && k[e] == OTHER;) e++;
                    if (e == p) {  // white space: leave the last one for the next word
                        size_t w = p;
                        while (w < end && is_ws(w)) w++;
                        e = w == end || w == p + 1 ? w : w - 1;
                    }
                    emit(p, e);
                }
                s = end;
            }
            return;
        }

        const size_t max_digits = split_ == Split::kDigits1 ? 1 : 3;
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
            if (e == p && k[p] == NUMBER) while (e < N && e < p + max_digits && k[e] == NUMBER) e++;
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
            emit(p, e);
        }
    }
};

}  // namespace bpe
