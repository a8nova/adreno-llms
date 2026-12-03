// Port of llama.cpp b11556 tokenization for the qwen35 BPE vocabulary:
//   special-token partition (llama-vocab.cpp tokenizer_st_partition), the qwen35 pre-tokenizer
//   (unicode.cpp unicode_regex_split_custom_qwen35), GPT-2 byte encoding (unicode_byte_to_utf8)
//   and the BPE merge loop (llama-vocab.cpp llm_tokenizer_bpe_session::tokenize).
#include "tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>

#include "unicode_flags.inc"

namespace {

enum : uint16_t {
    F_UNDEFINED = 0x0001, F_NUMBER = 0x0002, F_LETTER = 0x0004, F_SEPARATOR = 0x0008,
    F_ACCENT_MARK = 0x0010, F_PUNCTUATION = 0x0020, F_SYMBOL = 0x0040, F_CONTROL = 0x0080,
    F_WHITESPACE = 0x0100,
};
const uint32_t MAX_CODEPOINTS = 0x110000;

struct Flags {
    std::vector<uint16_t> f;
    Flags() : f(MAX_CODEPOINTS, F_UNDEFINED) {
        const size_t n = sizeof(k_uni_range_start) / sizeof(k_uni_range_start[0]);
        for (size_t i = 0; i + 1 < n; ++i)
            for (uint32_t c = k_uni_range_start[i]; c < k_uni_range_start[i + 1]; ++c) f[c] = k_uni_range_flags[i];
        for (uint32_t c : k_uni_whitespace) f[c] |= F_WHITESPACE;
    }
};
const Flags & flags_table() { static Flags t; return t; }
// unicode_cpt_flags_from_cpt: codepoints beyond the table are UNDEFINED (non-zero)
uint16_t cpt_flags(uint32_t c) { return c < MAX_CODEPOINTS ? flags_table().f[c] : F_UNDEFINED; }

// unicode.cpp unicode_cpt_from_utf8 / unicode_cpts_from_utf8 (invalid bytes -> U+FFFD, skip one byte)
std::vector<uint32_t> cpts_from_utf8(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        const uint8_t c = (uint8_t)s[i];
        auto cont = [&](size_t k) { return k < n && ((uint8_t)s[k] & 0xc0) == 0x80; };
        if (!(c & 0x80)) { out.push_back(c); i += 1; continue; }
        if (!(c & 0x40)) { out.push_back(0xFFFD); i += 1; continue; }
        if (!(c & 0x20)) {
            if (!cont(i + 1)) { out.push_back(0xFFFD); i += 1; continue; }
            out.push_back(((c & 0x1f) << 6) | ((uint8_t)s[i + 1] & 0x3f)); i += 2; continue;
        }
        if (!(c & 0x10)) {
            if (!cont(i + 1) || !cont(i + 2)) { out.push_back(0xFFFD); i += 1; continue; }
            out.push_back(((c & 0x0f) << 12) | (((uint8_t)s[i + 1] & 0x3f) << 6) | ((uint8_t)s[i + 2] & 0x3f));
            i += 3; continue;
        }
        if (!(c & 0x08)) {
            if (!cont(i + 1) || !cont(i + 2) || !cont(i + 3)) { out.push_back(0xFFFD); i += 1; continue; }
            out.push_back(((c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3f) << 12) | (((uint8_t)s[i + 2] & 0x3f) << 6) |
                          ((uint8_t)s[i + 3] & 0x3f));
            i += 4; continue;
        }
        out.push_back(0xFFFD); i += 1;
    }
    return out;
}

std::string cpt_to_utf8(uint32_t c) {
    std::string r;
    if (c <= 0x7f) r += (char)c;
    else if (c <= 0x7ff) { r += (char)(0xc0 | (c >> 6)); r += (char)(0x80 | (c & 0x3f)); }
    else if (c <= 0xffff) { r += (char)(0xe0 | (c >> 12)); r += (char)(0x80 | ((c >> 6) & 0x3f)); r += (char)(0x80 | (c & 0x3f)); }
    else { r += (char)(0xf0 | (c >> 18)); r += (char)(0x80 | ((c >> 12) & 0x3f)); r += (char)(0x80 | ((c >> 6) & 0x3f)); r += (char)(0x80 | (c & 0x3f)); }
    return r;
}

// GPT-2 bytes_to_unicode (unicode.cpp unicode_byte_to_utf8_map)
struct ByteMap {
    std::string enc[256];
    std::unordered_map<std::string, uint8_t> dec;
    ByteMap() {
        uint32_t map[256]; bool used[256] = {};
        for (int c = 0x21; c <= 0x7e; ++c) { map[c] = c; used[c] = true; }
        for (int c = 0xa1; c <= 0xac; ++c) { map[c] = c; used[c] = true; }
        for (int c = 0xae; c <= 0xff; ++c) { map[c] = c; used[c] = true; }
        int n = 0;
        for (int b = 0; b < 256; ++b) if (!used[b]) { map[b] = 256 + n; ++n; }
        for (int b = 0; b < 256; ++b) { enc[b] = cpt_to_utf8(map[b]); dec[enc[b]] = (uint8_t)b; }
    }
};
const ByteMap & byte_map() { static ByteMap m; return m; }

uint32_t ascii_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// unicode.cpp unicode_regex_split_custom_qwen35 (one offset span = the whole fragment)
std::vector<size_t> split_qwen35(const std::vector<uint32_t> & cpts) {
    std::vector<size_t> out;
    const size_t offset_ini = 0, offset_end = cpts.size();
    const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
    auto get_cpt = [&](size_t pos) -> uint32_t { return pos < offset_end ? cpts[pos] : OUT_OF_RANGE; };
    auto get_flags = [&](size_t pos) -> uint16_t { return pos < offset_end ? cpt_flags(cpts[pos]) : 0; };
    size_t prev_end = offset_ini;
    auto add_token = [&](size_t end) -> size_t {
        size_t len = end - prev_end;
        if (len > 0) out.push_back(len);
        prev_end = end;
        return len;
    };
    auto is_ws = [](uint16_t f) { return (f & F_WHITESPACE) != 0; };
    auto is_l = [](uint16_t f) { return (f & F_LETTER) != 0; };
    auto is_m = [](uint16_t f) { return (f & F_ACCENT_MARK) != 0; };
    auto is_n = [](uint16_t f) { return (f & F_NUMBER) != 0; };
    for (size_t pos = offset_ini; pos < offset_end;) {
        const uint32_t cpt = get_cpt(pos);
        const uint16_t flags = get_flags(pos);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < offset_end) {
            uint32_t nx = ascii_lower(get_cpt(pos + 1));
            if (nx == 's' || nx == 't' || nx == 'm' || nx == 'd') { pos += add_token(pos + 2); continue; }
            if (pos + 2 < offset_end) {
                uint32_t nn = ascii_lower(get_cpt(pos + 2));
                if ((nx == 'r' && nn == 'e') || (nx == 'v' && nn == 'e') || (nx == 'l' && nn == 'l')) {
                    pos += add_token(pos + 3); continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || is_n(flags))) {
            if (is_l(flags) || is_m(flags) || is_m(get_flags(pos + 1)) || is_l(get_flags(pos + 1))) {
                pos++;
                while (is_l(get_flags(pos)) || is_m(get_flags(pos))) pos++;
                add_token(pos);
                continue;
            }
        }
        // \p{N}
        if (is_n(flags)) { pos++; add_token(pos); continue; }
        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        uint16_t flags2 = (cpt == ' ' ? get_flags(pos + 1) : flags);
        if (!(is_ws(flags2) || is_l(flags2) || is_m(flags2) || is_n(flags2)) && flags) {
            pos += (cpt == ' ');
            while (!(is_ws(flags2) || is_l(flags2) || is_m(flags2) || is_n(flags2)) && flags2) flags2 = get_flags(++pos);
            uint32_t c2 = get_cpt(pos);
            while (c2 == '\r' || c2 == '\n') c2 = get_cpt(++pos);
            add_token(pos);
            continue;
        }
        size_t num_ws = 0, last_rn = 0;
        while (is_ws(get_flags(pos + num_ws))) {
            uint32_t c2 = get_cpt(pos + num_ws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + num_ws + 1;
            num_ws++;
        }
        if (last_rn > 0) { pos = last_rn; add_token(pos); continue; }                       // \s*[\r\n]+
        if (num_ws > 1 && get_cpt(pos + num_ws) != OUT_OF_RANGE) { pos += num_ws - 1; add_token(pos); continue; }  // \s+(?!\S)
        if (num_ws > 0) { pos += num_ws; add_token(pos); continue; }                         // \s+
        add_token(++pos);
    }
    return out;
}

int utf8_len(uint8_t c) {
    static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return lookup[c >> 4];
}

struct Bigram { int left, right; std::string text; int rank; };
struct BigramCmp {
    bool operator()(const Bigram & l, const Bigram & r) const {
        return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
    }
};
struct Sym { int prev, next; const char * text; size_t n; };

}  // namespace

bool Tokenizer::load(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4]; uint32_t hdr[3];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "TKB1", 4) || fread(hdr, 4, 3, f) != 3) { fclose(f); return false; }
    eog.resize(hdr[2]);
    if (fread(eog.data(), 4, hdr[2], f) != hdr[2]) { fclose(f); return false; }
    text.resize(hdr[0]); type.resize(hdr[0]);
    for (uint32_t i = 0; i < hdr[0]; ++i) {
        int32_t ty; uint16_t len;
        if (fread(&ty, 4, 1, f) != 1 || fread(&len, 2, 1, f) != 1) { fclose(f); return false; }
        text[i].resize(len);
        if (len && fread(&text[i][0], 1, len, f) != len) { fclose(f); return false; }
        type[i] = ty;
        tok_id[text[i]] = (int)i;
    }
    for (uint32_t i = 0; i < hdr[1]; ++i) {
        uint16_t len; std::string m;
        if (fread(&len, 2, 1, f) != 1) { fclose(f); return false; }
        m.resize(len);
        if (len && fread(&m[0], 1, len, f) != len) { fclose(f); return false; }
        merge_rank[m] = (int)i;
    }
    fclose(f);
    // llama-vocab.cpp cache_special_tokens: CONTROL | USER_DEFINED | UNKNOWN, longest text first
    for (size_t i = 0; i < text.size(); ++i) if (type[i] == 2 || type[i] == 3 || type[i] == 4) specials.push_back((int)i);
    std::stable_sort(specials.begin(), specials.end(), [&](int a, int b) { return text[a].size() > text[b].size(); });
    return true;
}

bool Tokenizer::is_eog(int id) const { return std::find(eog.begin(), eog.end(), id) != eog.end(); }

std::vector<int> Tokenizer::encode(const std::string & s) const {
    // fragments: (is_token, token id or text)
    struct Frag { int tok; std::string raw; };
    std::vector<Frag> frags{{-1, s}};
    for (int sid : specials) {
        const std::string & st = text[sid];
        if (st.empty()) continue;
        std::vector<Frag> nf;
        for (auto & fr : frags) {
            if (fr.tok >= 0) { nf.push_back(fr); continue; }
            size_t start = 0;
            while (true) {
                size_t m = fr.raw.find(st, start);
                if (m == std::string::npos) break;
                if (m > start) nf.push_back({-1, fr.raw.substr(start, m - start)});
                nf.push_back({sid, ""});
                start = m + st.size();
            }
            if (start < fr.raw.size()) nf.push_back({-1, fr.raw.substr(start)});
        }
        frags.swap(nf);
    }
    std::vector<int> out;
    const ByteMap & bm = byte_map();
    for (auto & fr : frags) {
        if (fr.tok >= 0) { out.push_back(fr.tok); continue; }
        const std::vector<uint32_t> cpts = cpts_from_utf8(fr.raw);
        const std::vector<size_t> lens = split_qwen35(cpts);
        size_t cp = 0;
        for (size_t wl : lens) {
            std::string word;   // re-encoded UTF-8 bytes of the word, then GPT-2 byte-encoded
            std::string utf;
            for (size_t k = 0; k < wl; ++k) utf += cpt_to_utf8(cpts[cp + k]);
            cp += wl;
            for (unsigned char c : utf) word += bm.enc[c];
            // BPE merge loop
            std::vector<Sym> syms;
            size_t off = 0; int index = 0;
            while (off < word.size()) {
                Sym sy;
                size_t cl = std::min(word.size() - off, (size_t)utf8_len((uint8_t)word[off]));
                sy.text = word.c_str() + off; sy.n = cl; off += cl;
                sy.prev = index - 1; sy.next = off == word.size() ? -1 : index + 1;
                index++;
                syms.push_back(sy);
            }
            std::priority_queue<Bigram, std::vector<Bigram>, BigramCmp> q;
            auto add_bigram = [&](int l, int r) {
                if (l == -1 || r == -1) return;
                std::string lt(syms[l].text, syms[l].n), rt(syms[r].text, syms[r].n);
                auto it = merge_rank.find(lt + " " + rt);
                if (it == merge_rank.end()) return;
                q.push({l, r, lt + rt, it->second});
            };
            for (int i = 1; i < (int)syms.size(); ++i) add_bigram(i - 1, i);
            while (!q.empty()) {
                Bigram bg = q.top(); q.pop();
                Sym & ls = syms[bg.left];
                Sym & rs = syms[bg.right];
                if (ls.n == 0 || rs.n == 0) continue;
                if (std::string(ls.text, ls.n) + std::string(rs.text, rs.n) != bg.text) continue;
                ls.n += rs.n; rs.n = 0;
                ls.next = rs.next;
                if (rs.next >= 0) syms[rs.next].prev = bg.left;
                add_bigram(ls.prev, bg.left);
                add_bigram(bg.left, ls.next);
            }
            for (auto & sy : syms) {
                if (sy.n == 0) continue;
                std::string str(sy.text, sy.n);
                auto it = tok_id.find(str);
                if (it != tok_id.end()) { out.push_back(it->second); continue; }
                for (char c : str) {
                    auto jt = tok_id.find(std::string(1, c));
                    if (jt != tok_id.end()) out.push_back(jt->second);
                }
            }
        }
    }
    return out;
}

std::string Tokenizer::piece(int id) const {
    if (id < 0 || id >= (int)text.size()) return "";
    const int ty = type[id];
    if (ty == 2 || ty == 3 || ty == 4) return text[id];
    if (ty == 1) {   // llama_decode_text
        const ByteMap & bm = byte_map();
        std::string r;
        for (uint32_t c : cpts_from_utf8(text[id])) {
            auto it = bm.dec.find(cpt_to_utf8(c));
            if (it != bm.dec.end()) r += (char)it->second;
            else r += cpt_to_utf8(c);
        }
        return r;
    }
    return "";
}
