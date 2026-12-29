// Byte-level BPE tokenizer equivalent to the checkpoint's tokenizer.json (tokenizers library): added tokens split
// first (longest match), then the Split pre-tokenizer regex
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// matched by hand, then BPE with ignore_merges (a pre-token that is a vocab entry is emitted whole).
// Only id <-> text lookup: no numeric work.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct Tokenizer {
    std::vector<std::string> id2bytes;
    std::unordered_map<std::string, int> bytes2id;
    std::unordered_map<uint64_t, std::pair<int, int>> merges;  // (a, b) -> (rank, merged id)
    struct Added { int id; bool special; std::string s; };
    std::vector<Added> added;
    std::vector<std::pair<uint32_t, uint32_t>> letters, numbers;
    int byte_id[256];

    static std::string unhex(const char* h) {
        std::string o;
        for (; h[0] && h[1] && h[0] != '\n'; h += 2) {
            auto v = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
            o.push_back((char)(v(h[0]) * 16 + v(h[1])));
        }
        return o;
    }

    bool load(const char* path) {
        FILE* f = fopen(path, "r");
        if (!f) return false;
        static char line[1 << 16];
        int n;
        if (fscanf(f, "vocab %d\n", &n) != 1) return false;
        id2bytes.resize(n);
        for (int i = 0; i < n; i++) {
            if (!fgets(line, sizeof line, f)) return false;
            char* sp = strchr(line, ' ');
            int id = atoi(line);
            std::string b = sp ? unhex(sp + 1) : std::string();
            if (id >= (int)id2bytes.size()) id2bytes.resize(id + 1);
            id2bytes[id] = b;
            bytes2id[b] = id;
        }
        if (fscanf(f, "merges %d\n", &n) != 1) return false;
        merges.reserve(n * 2);
        for (int r = 0; r < n; r++) {
            int a, b, c;
            if (fscanf(f, "%d %d %d\n", &a, &b, &c) != 3) return false;
            uint64_t key = ((uint64_t)a << 32) | (uint32_t)b;
            if (!merges.count(key)) merges[key] = {r, c};
        }
        if (fscanf(f, "added %d\n", &n) != 1) return false;
        for (int i = 0; i < n; i++) {
            if (!fgets(line, sizeof line, f)) return false;
            int id, sp;
            char hex[4096];
            if (sscanf(line, "%d %d %4095s", &id, &sp, hex) != 3) return false;
            added.push_back({id, sp != 0, unhex(hex)});
        }
        for (auto* tab : {&letters, &numbers}) {
            char name[32];
            if (fscanf(f, "%31s %d\n", name, &n) != 2) return false;
            tab->resize(n);
            for (int i = 0; i < n; i++)
                if (fscanf(f, "%u %u\n", &(*tab)[i].first, &(*tab)[i].second) != 2) return false;
        }
        fclose(f);
        for (int b = 0; b < 256; b++) {
            auto it = bytes2id.find(std::string(1, (char)b));
            byte_id[b] = it == bytes2id.end() ? -1 : it->second;
        }
        return true;
    }

    static bool in(const std::vector<std::pair<uint32_t, uint32_t>>& t, uint32_t c) {
        auto it = std::upper_bound(t.begin(), t.end(), std::make_pair(c, 0xFFFFFFFFu));
        if (it == t.begin()) return false;
        --it;
        return c >= it->first && c <= it->second;
    }
    bool isL(uint32_t c) const { return in(letters, c); }
    bool isN(uint32_t c) const { return in(numbers, c); }
    static bool isS(uint32_t c) {
        return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
               c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
    }
    static bool isCRLF(uint32_t c) { return c == '\r' || c == '\n'; }

    // UTF-8 -> code points with byte offsets (invalid bytes map to themselves as U+FFFD-like singletons)
    static void decode_utf8(const std::string& s, std::vector<uint32_t>& cp, std::vector<int>& off) {
        cp.clear();
        off.clear();
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = s[i];
            int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            if (i + len > s.size()) len = 1;
            uint32_t v = len == 1 ? c : c & (0x7F >> len);
            for (int k = 1; k < len; k++) v = (v << 6) | (s[i + k] & 0x3F);
            cp.push_back(v);
            off.push_back((int)i);
            i += len;
        }
        off.push_back((int)s.size());
    }

    void pretokenize(const std::string& s, std::vector<std::string>& out) const {
        std::vector<uint32_t> c;
        std::vector<int> off;
        decode_utf8(s, c, off);
        int n = (int)c.size(), i = 0;
        auto lower = [](uint32_t x) { return x < 128 ? (uint32_t)tolower((int)x) : x; };
        while (i < n) {
            int e = -1;
            // 1: contractions
            if (c[i] == '\'' && i + 1 < n) {
                uint32_t a = lower(c[i + 1]), b = i + 2 < n ? lower(c[i + 2]) : 0;
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
                else if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
            }
            // 2: [^\r\n\p{L}\p{N}]?\p{L}+
            if (e < 0) {
                int j = i;
                if (!isCRLF(c[j]) && !isL(c[j]) && !isN(c[j]) && j + 1 < n && isL(c[j + 1])) j++;
                if (isL(c[j])) {
                    while (j < n && isL(c[j])) j++;
                    e = j;
                }
            }
            // 3: \p{N}{1,3}
            if (e < 0 && isN(c[i])) {
                int j = i;
                while (j < n && j < i + 3 && isN(c[j])) j++;
                e = j;
            }
            // 4: ' ?[^\s\p{L}\p{N}]+[\r\n]*'
            if (e < 0) {
                int j = i;
                auto punct = [&](int k) { return k < n && !isS(c[k]) && !isL(c[k]) && !isN(c[k]); };
                if (c[j] == ' ' && punct(j + 1)) j++;
                if (punct(j)) {
                    while (punct(j)) j++;
                    while (j < n && isCRLF(c[j])) j++;
                    e = j;
                }
            }
            if (e < 0 && isS(c[i])) {
                int j = i;
                while (j < n && isS(c[j])) j++;
                // 5: \s*[\r\n]+  -> up to the last CR/LF of the whitespace run
                int last = -1;
                for (int k = i; k < j; k++)
                    if (isCRLF(c[k])) last = k;
                if (last >= 0) e = last + 1;
                // 6: \s+(?!\S)
                else if (j == n) e = j;
                else if (j - i >= 2) e = j - 1;
                // 7: \s+
                else e = j;
            }
            if (e < 0) e = i + 1;  // unreachable for valid input; keeps progress
            out.push_back(s.substr(off[i], off[e] - off[i]));
            i = e;
        }
    }

    void bpe(const std::string& w, std::vector<int>& ids) const {
        auto it = bytes2id.find(w);
        if (it != bytes2id.end()) {
            ids.push_back(it->second);
            return;
        }
        std::vector<int> sym;
        for (unsigned char b : w) sym.push_back(byte_id[b]);
        while (sym.size() > 1) {
            int best = 0x7fffffff, bi = -1, bid = -1;
            for (size_t k = 0; k + 1 < sym.size(); k++) {
                auto m = merges.find(((uint64_t)sym[k] << 32) | (uint32_t)sym[k + 1]);
                if (m != merges.end() && m->second.first < best) {
                    best = m->second.first;
                    bi = (int)k;
                    bid = m->second.second;
                }
            }
            if (bi < 0) break;
            sym[bi] = bid;
            sym.erase(sym.begin() + bi + 1);
        }
        ids.insert(ids.end(), sym.begin(), sym.end());
    }

    std::vector<int> encode(const std::string& s) const {
        std::vector<int> ids;
        size_t i = 0, seg = 0;
        auto flush = [&](size_t end) {
            if (end > seg) {
                std::vector<std::string> words;
                pretokenize(s.substr(seg, end - seg), words);
                for (auto& w : words) bpe(w, ids);
            }
        };
        while (i < s.size()) {
            int best = -1;
            size_t blen = 0;
            for (size_t a = 0; a < added.size(); a++) {
                const std::string& t = added[a].s;
                if (t.size() > blen && s.compare(i, t.size(), t) == 0) {
                    best = (int)a;
                    blen = t.size();
                }
            }
            if (best >= 0) {
                flush(i);
                ids.push_back(added[best].id);
                i += blen;
                seg = i;
            } else {
                i++;
            }
        }
        flush(s.size());
        return ids;
    }

    std::string token_bytes(int id) const {
        for (auto& a : added)
            if (a.id == id) return a.s;
        if (id >= 0 && id < (int)id2bytes.size()) return id2bytes[id];
        return std::string();
    }

    // join bytes, invalid UTF-8 -> U+FFFD (Python's errors="replace"), drop a trailing U+FFFD (cut character)
    std::string decode(const std::vector<int>& toks) const {
        std::string b;
        for (int t : toks) b += token_bytes(t);
        std::string o;
        size_t i = 0;
        const char* rep = "\xEF\xBF\xBD";
        while (i < b.size()) {
            unsigned char c = b[i];
            int len = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
            if (len == 0) { o += rep; i++; continue; }
            size_t k = 1;
            for (; k < (size_t)len && i + k < b.size(); k++) {
                unsigned char d = b[i + k];
                unsigned char lo = 0x80, hi = 0xBF;
                if (k == 1) {
                    if (c == 0xE0) lo = 0xA0;
                    if (c == 0xED) hi = 0x9F;
                    if (c == 0xF0) lo = 0x90;
                    if (c == 0xF4) hi = 0x8F;
                }
                if (d < lo || d > hi) break;
            }
            if (k == (size_t)len) { o.append(b, i, len); i += len; }
            else { o += rep; i += k; }
        }
        while (o.size() >= 3 && o.compare(o.size() - 3, 3, rep) == 0) o.resize(o.size() - 3);
        return o;
    }
};
