// Constrained decoding shared by the text engines (bonsai-2-5-27b, lfm2-5-350m, functiongemma-270m-it).
//
// One reply can be held to a grammar: the engine masks the logits of every step before sampling or argmax,
// so only tokens that keep the reply a prefix of something valid survive. Two grammars:
//
//   /grammar choices ["yes","no","maybe"]   the reply is exactly one of the strings
//   /grammar json <schema>                  the reply is compact JSON of the schema's shape
//   /grammar off                            drop an armed grammar
//
// A grammar applies to the NEXT reply only, then resets (see docs/PROTOCOL.md).
//
// How the masking works. Both grammars compile to one byte-level pushdown matcher (a stack of frames, one per
// open JSON value). A choice list (or a JSON enum) is a byte trie of the allowed strings. The vocabulary is
// pre-sorted into buckets by first byte, so a step only checks the tokens whose first byte the matcher accepts
// now; each such token's bytes are fed to a copy of the matcher state. Inside free string content (the common
// case for JSON values) tokens that are plain text (no quote, backslash, control byte, or broken UTF-8) are
// accepted in bulk without being fed. End-of-generation tokens are allowed exactly when the value is complete;
// once nothing else can follow, they are the only tokens allowed.
//
// Supported JSON Schema subset (anything else is rejected with an error, never silently ignored):
//   {"type":"object","properties":{...}}   every property is emitted, in the order given ("required" ignored;
//                                           no other keys). An object with no properties is {}.
//   {"type":"array","items":{...},"minItems":n,"maxItems":n}
//   {"type":"string","minLength":n,"maxLength":n}   (lengths count code points; an escape counts as one)
//   {"type":"integer"}  {"type":"number"} (no exponent)  {"type":"boolean"}  {"type":"null"}
//   {"enum":[...]} / {"const":v}  any JSON literals (strings, numbers, booleans, null)
// Output is compact: no whitespace except at most one space after ':' and ','. Integers have at most 15
// digits, fractions at most 10, so a reply cannot run on forever outside a string.
//
// Header-only, C++17, no dependencies. Engines include it with -I<repo>/src/common.
#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace nnopt_grammar {

// ------------------------------------------------------------------ JSON values (for the command arguments)
struct JV {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double n = 0;
    std::string s, num_text;   // num_text: the number as written (kept for enum literals)
    std::vector<JV> a;
    std::vector<std::pair<std::string, JV>> o;   // in document order
    const JV * get(const char * k) const {
        for (const auto & kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

inline void utf8_append(std::string & out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
    else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
}

class JParser {
public:
    explicit JParser(const std::string & s) : p_(s.data()), e_(s.data() + s.size()) {}
    bool parse(JV & v, std::string * err) {
        ws();
        bool ok = value(v, 0);
        if (ok) { ws(); if (p_ != e_) ok = fail("trailing characters after the JSON value"); }
        if (!ok && err) *err = msg_.empty() ? "bad JSON" : msg_;
        return ok;
    }
private:
    const char * p_, * e_;
    std::string msg_;
    void ws() { while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_; }
    bool fail(const char * m) { if (msg_.empty()) msg_ = m; return false; }
    bool lit(const char * w) {
        const size_t n = strlen(w);
        if ((size_t)(e_ - p_) < n || strncmp(p_, w, n) != 0) return fail("bad literal");
        p_ += n; return true;
    }
    static int hex(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }
    bool u4(uint32_t & v) {
        if (e_ - p_ < 4) return fail("bad \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) { const int h = hex(p_[i]); if (h < 0) return fail("bad \\u escape"); v = v * 16 + h; }
        p_ += 4; return true;
    }
    bool str(std::string & out) {   // at the opening quote
        ++p_;
        while (p_ < e_) {
            const unsigned char c = (unsigned char)*p_++;
            if (c == '"') return true;
            if (c < 0x20) return fail("control character in a string");
            if (c != '\\') { out += (char)c; continue; }
            if (p_ >= e_) break;
            const char x = *p_++;
            switch (x) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp;
                    if (!u4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && e_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        uint32_t lo;
                        if (!u4(lo)) return false;
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else return fail("bad surrogate pair");
                    }
                    utf8_append(out, cp);
                    break;
                }
                default: return fail("bad escape in a string");
            }
        }
        return fail("unterminated string");
    }
    bool value(JV & v, int depth) {
        if (depth > 64) return fail("JSON nested too deep");
        ws();
        if (p_ >= e_) return fail("unexpected end of JSON");
        const char c = *p_;
        if (c == '{') {
            v.t = JV::OBJ; ++p_; ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return true; }
            for (;;) {
                ws();
                if (p_ >= e_ || *p_ != '"') return fail("expected a key");
                std::string k;
                if (!str(k)) return false;
                ws();
                if (p_ >= e_ || *p_ != ':') return fail("expected ':'");
                ++p_;
                v.o.emplace_back(std::move(k), JV());
                if (!value(v.o.back().second, depth + 1)) return false;
                ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == '}') { ++p_; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.t = JV::ARR; ++p_; ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return true; }
            for (;;) {
                v.a.emplace_back();
                if (!value(v.a.back(), depth + 1)) return false;
                ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == ']') { ++p_; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.t = JV::STR; return str(v.s); }
        if (c == 't') { v.t = JV::BOOL; v.b = true; return lit("true"); }
        if (c == 'f') { v.t = JV::BOOL; v.b = false; return lit("false"); }
        if (c == 'n') { v.t = JV::NUL; return lit("null"); }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char * b = p_;
            if (*p_ == '-') ++p_;
            if (p_ >= e_ || !(*p_ >= '0' && *p_ <= '9')) return fail("bad number");
            while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' || *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) ++p_;
            v.t = JV::NUM; v.num_text.assign(b, p_); v.n = strtod(v.num_text.c_str(), nullptr);
            return true;
        }
        return fail("unexpected character in JSON");
    }
};

inline bool parse_json(const std::string & s, JV & v, std::string * err) { return JParser(s).parse(v, err); }

// a JSON string literal (with quotes) for s
inline std::string json_quote(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o + "\"";
}

// compact JSON text of a value (enum / const literals)
inline std::string json_dump(const JV & v) {
    switch (v.t) {
        case JV::NUL: return "null";
        case JV::BOOL: return v.b ? "true" : "false";
        case JV::NUM: return v.num_text;
        case JV::STR: return json_quote(v.s);
        case JV::ARR: {
            std::string o = "[";
            for (size_t i = 0; i < v.a.size(); ++i) { if (i) o += ","; o += json_dump(v.a[i]); }
            return o + "]";
        }
        case JV::OBJ: {
            std::string o = "{";
            for (size_t i = 0; i < v.o.size(); ++i) { if (i) o += ","; o += json_quote(v.o[i].first) + ":" + json_dump(v.o[i].second); }
            return o + "}";
        }
    }
    return "null";
}

// ------------------------------------------------------------------ compiled grammar
struct Trie {
    struct N { std::vector<std::pair<unsigned char, int>> next; bool end = false; };
    std::vector<N> n{N()};
    void add(const std::string & s) {
        int c = 0;
        for (unsigned char ch : s) {
            int nx = child(c, ch);
            if (nx < 0) { nx = (int)n.size(); n[c].next.push_back({ch, nx}); n.emplace_back(); }
            c = nx;
        }
        n[c].end = true;
    }
    int child(int c, unsigned char ch) const {
        for (const auto & kv : n[c].next) if (kv.first == ch) return kv.second;
        return -1;
    }
    std::vector<int> dist;   // bytes from a node to the nearest end (finish() fills it)
    void finish() {          // children always come after their parent, so one backward pass does it
        dist.assign(n.size(), INT_MAX / 4);
        for (int i = (int)n.size() - 1; i >= 0; --i) {
            if (n[i].end) dist[i] = 0;
            for (const auto & kv : n[i].next) dist[i] = std::min(dist[i], 1 + dist[kv.second]);
        }
    }
};

enum Kind { K_LIT, K_STRING, K_INT, K_NUM, K_ARRAY, K_OBJECT };
static const int kMaxIntDigits = 15, kMaxFracDigits = 10, kMaxDepth = 32;

struct Node {
    Kind k = K_LIT;
    int trie = -1;                                // K_LIT
    int min_len = 0, max_len = -1;                // K_STRING (code points)
    int item = -1, min_items = 0, max_items = -1; // K_ARRAY
    std::vector<std::string> keys;                // K_OBJECT: "\"key\":" per property, in order
    std::vector<int> vals;                        // K_OBJECT: the property schemas
};

struct Grammar {
    std::vector<Node> nodes;
    std::vector<Trie> tries;
    int root = -1;
    std::string what;   // "choices" / "json"

    std::vector<int> minlen;   // bytes of the shortest whole value of each node (finish() fills it)

    int lit_node(const std::vector<std::string> & lits) {
        Trie t;
        for (const auto & s : lits) t.add(s);
        t.finish();
        tries.push_back(std::move(t));
        Node nd; nd.k = K_LIT; nd.trie = (int)tries.size() - 1;
        nodes.push_back(nd);
        return (int)nodes.size() - 1;
    }

    // after compiling: shortest value lengths (children have lower indices than their parents)
    void finish() {
        minlen.assign(nodes.size(), 0);
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Node & n = nodes[i];
            int & m = minlen[i];
            switch (n.k) {
                case K_LIT: m = tries[n.trie].dist[0]; break;
                case K_STRING: m = 2 + n.min_len; break;
                case K_INT: case K_NUM: m = 1; break;
                case K_ARRAY: m = 2 + n.min_items * minlen[n.item] + std::max(0, n.min_items - 1); break;
                case K_OBJECT:
                    m = 2 + std::max(0, (int)n.keys.size() - 1);
                    for (size_t k = 0; k < n.keys.size(); ++k) m += (int)n.keys[k].size() + minlen[n.vals[k]];
                    break;
            }
        }
    }

    // schema -> node index; -1 with *err on an unsupported schema
    int compile(const JV & s, std::string * err, int depth = 0) {
        if (depth > kMaxDepth - 2) { *err = "schema nested too deep"; return -1; }
        if (s.t != JV::OBJ) { *err = "a schema must be a JSON object"; return -1; }
        for (const char * bad : {"anyOf", "oneOf", "allOf", "not", "$ref", "patternProperties", "pattern", "if"})
            if (s.get(bad)) { *err = std::string("unsupported schema keyword \"") + bad + "\""; return -1; }
        if (const JV * e = s.get("enum")) {
            if (e->t != JV::ARR || e->a.empty()) { *err = "\"enum\" must be a non-empty array"; return -1; }
            std::vector<std::string> lits;
            for (const auto & v : e->a) {
                if (v.t == JV::ARR || v.t == JV::OBJ) { *err = "\"enum\" values must be strings, numbers, booleans or null"; return -1; }
                lits.push_back(json_dump(v));
            }
            return lit_node(lits);
        }
        if (const JV * c = s.get("const")) {
            if (c->t == JV::ARR || c->t == JV::OBJ) { *err = "\"const\" must be a string, number, boolean or null"; return -1; }
            return lit_node({json_dump(*c)});
        }
        std::string type;
        if (const JV * t = s.get("type")) {
            if (t->t != JV::STR) { *err = "\"type\" must be one string (type unions are not supported)"; return -1; }
            type = t->s;
        } else if (s.get("properties")) type = "object";
        else if (s.get("items")) type = "array";
        else { *err = "schema has no \"type\""; return -1; }
        auto num = [&](const char * k, int def) -> int {
            const JV * v = s.get(k);
            return v && v->t == JV::NUM && v->n >= 0 ? (int)v->n : def;
        };
        Node nd;
        if (type == "string") {
            nd.k = K_STRING; nd.min_len = num("minLength", 0); nd.max_len = num("maxLength", -1);
            if (nd.max_len >= 0 && nd.max_len < nd.min_len) { *err = "maxLength < minLength"; return -1; }
        } else if (type == "integer") nd.k = K_INT;
        else if (type == "number") nd.k = K_NUM;
        else if (type == "boolean") return lit_node({"true", "false"});
        else if (type == "null") return lit_node({"null"});
        else if (type == "array") {
            const JV * it = s.get("items");
            if (!it) { *err = "an array schema needs \"items\""; return -1; }
            const int item = compile(*it, err, depth + 1);
            if (item < 0) return -1;
            nd.k = K_ARRAY; nd.item = item; nd.min_items = num("minItems", 0); nd.max_items = num("maxItems", -1);
            if (nd.max_items >= 0 && nd.max_items < nd.min_items) { *err = "maxItems < minItems"; return -1; }
        } else if (type == "object") {
            nd.k = K_OBJECT;
            if (const JV * p = s.get("properties")) {
                if (p->t != JV::OBJ) { *err = "\"properties\" must be an object"; return -1; }
                for (const auto & kv : p->o) {
                    const int v = compile(kv.second, err, depth + 1);
                    if (v < 0) return -1;
                    nd.keys.push_back(json_quote(kv.first) + ":");
                    nd.vals.push_back(v);
                }
            }
        } else { *err = "unsupported type \"" + type + "\""; return -1; }
        nodes.push_back(nd);
        return (int)nodes.size() - 1;
    }
};

// ------------------------------------------------------------------ matcher state
struct Frame { int node, phase, a, b; };
// a: K_LIT trie node | K_STRING code points so far | K_INT/K_NUM integer digits | K_OBJECT byte in the key | -
// b: K_STRING UTF-8 continuation bytes still due, + 256 * the lead byte until the first one came (or \u hex
//    digits left) | K_NUM fraction digits |
//    K_ARRAY items so far | K_OBJECT property index
struct State {
    int depth = 0;
    bool done = false;    // the root value is complete
    bool sp = false;      // one optional space may come next (after ':' or ',')
    Frame f[kMaxDepth];
    State() = default;
    State(const State & o) { *this = o; }
    State & operator=(const State & o) {   // copies only the live frames
        depth = o.depth; done = o.done; sp = o.sp;
        if (depth > 0) memcpy(f, o.f, sizeof(Frame) * depth);
        return *this;
    }
};

// UTF-8 (RFC 3629): continuation bytes a lead byte needs (0 = not a lead byte), and the range its first one must be in
inline int utf8_need(unsigned char c) { return c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : 0; }
inline bool utf8_first_ok(unsigned char lead, unsigned char c) {
    if (lead == 0xE0) return c >= 0xA0 && c <= 0xBF;
    if (lead == 0xED) return c >= 0x80 && c <= 0x9F;   // no UTF-16 surrogates
    if (lead == 0xF0) return c >= 0x90 && c <= 0xBF;
    if (lead == 0xF4) return c >= 0x80 && c <= 0x8F;
    return (c & 0xC0) == 0x80;
}

inline void child_done(const Grammar & g, State & s) {
    if (--s.depth == 0) { s.done = true; return; }
    Frame & p = s.f[s.depth - 1];
    const Node & n = g.nodes[p.node];
    if (n.k == K_ARRAY) { p.b++; p.phase = 2; }
    else if (n.k == K_OBJECT) { p.b++; p.phase = p.b == (int)n.keys.size() ? 9 : 3; }
}

inline bool push(const Grammar & g, State & s, int node) {
    (void)g;
    if (s.depth >= kMaxDepth) return false;
    s.f[s.depth++] = Frame{node, 0, 0, 0};
    return true;
}

// feed one byte; false = it cannot come next (the state is then undefined: feed copies)
inline bool feed(const Grammar & g, State & s, unsigned char c) {
    if (s.done) return false;
    if (s.sp) { s.sp = false; if (c == ' ') return true; }
    for (;;) {
        if (s.depth == 0) return false;
        Frame & f = s.f[s.depth - 1];
        const Node & n = g.nodes[f.node];
        switch (n.k) {
            case K_LIT: {
                const Trie & t = g.tries[n.trie];
                const int nx = t.child(f.a, c);
                if (nx >= 0) {
                    f.a = nx;
                    if (t.n[nx].end && t.n[nx].next.empty()) child_done(g, s);
                    return true;
                }
                if (t.n[f.a].end) { child_done(g, s); continue; }   // complete: the byte belongs to the parent
                return false;
            }
            case K_STRING:
                if (f.phase == 0) { if (c != '"') return false; f.phase = 1; return true; }
                if (f.phase == 1) {
                    if (f.b > 0) {
                        const unsigned char lead = (unsigned char)(f.b >> 8);
                        if (lead ? !utf8_first_ok(lead, c) : (c & 0xC0) != 0x80) return false;
                        f.b = (f.b & 0xFF) - 1;
                        return true;
                    }
                    if (c == '"') { if (f.a < n.min_len) return false; child_done(g, s); return true; }
                    if (n.max_len >= 0 && f.a >= n.max_len) return false;
                    if (c == '\\') { f.phase = 2; return true; }
                    if (c < 0x20) return false;
                    if (c < 0x80) { f.a++; return true; }
                    if (!utf8_need(c)) return false;
                    f.b = utf8_need(c) | (c << 8);
                    f.a++;
                    return true;
                }
                if (f.phase == 2) {
                    if (c == 'u') { f.phase = 3; f.b = 4; return true; }
                    if (!strchr("\"\\/bfnrt", c) || c == 0) return false;
                    f.phase = 1; f.a++; return true;
                }
                // phase 3: \u hex digits
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
                if (--f.b == 0) { f.phase = 1; f.a++; }
                return true;
            case K_INT:
            case K_NUM: {
                const bool dig = c >= '0' && c <= '9';
                switch (f.phase) {
                    case 0:
                        if (c == '-') { f.phase = 1; return true; }
                        [[fallthrough]];
                    case 1:
                        if (c == '0') { f.phase = 3; return true; }
                        if (dig) { f.phase = 2; f.a = 1; return true; }
                        return false;
                    case 2:
                        if (dig) { if (f.a >= kMaxIntDigits) return false; f.a++; return true; }
                        if (n.k == K_NUM && c == '.') { f.phase = 4; return true; }
                        child_done(g, s); continue;
                    case 3:
                        if (n.k == K_NUM && c == '.') { f.phase = 4; return true; }
                        child_done(g, s); continue;
                    case 4:
                        if (dig) { f.phase = 5; f.b = 1; return true; }
                        return false;
                    default:   // 5: fraction digits
                        if (dig) { if (f.b >= kMaxFracDigits) return false; f.b++; return true; }
                        child_done(g, s); continue;
                }
            }
            case K_ARRAY:
                switch (f.phase) {
                    case 0: if (c != '[') return false; f.phase = 1; return true;
                    case 1:
                        if (c == ']') { if (n.min_items > 0) return false; child_done(g, s); return true; }
                        if (n.max_items == 0) return false;
                        f.phase = 2;   // after the item
                        if (!push(g, s, n.item)) return false;
                        continue;
                    case 2:
                        if (c == ',') {
                            if (n.max_items >= 0 && f.b >= n.max_items) return false;
                            f.phase = 3; s.sp = true; return true;
                        }
                        if (c == ']') { if (f.b < n.min_items) return false; child_done(g, s); return true; }
                        return false;
                    default:   // 3: the next item
                        f.phase = 2;
                        if (!push(g, s, n.item)) return false;
                        continue;
                }
            case K_OBJECT:
                switch (f.phase) {
                    case 0:
                        if (c != '{') return false;
                        f.phase = n.keys.empty() ? 9 : 1; f.a = 0; f.b = 0;
                        return true;
                    case 1: {
                        const std::string & k = n.keys[f.b];
                        if ((unsigned char)k[f.a] != c) return false;
                        if (++f.a == (int)k.size()) { f.phase = 2; s.sp = true; }
                        return true;
                    }
                    case 2:
                        f.phase = 8;   // value open (child_done moves on)
                        if (!push(g, s, n.vals[f.b])) return false;
                        continue;
                    case 3:
                        if (c != ',') return false;
                        f.phase = 1; f.a = 0; s.sp = true;
                        return true;
                    case 9:
                        if (c != '}') return false;
                        child_done(g, s); return true;
                    default: return false;
                }
        }
        return false;
    }
}

// the value is complete if the reply ended here
inline bool can_end(const Grammar & g, const State & s) {
    if (s.done) return true;
    if (s.depth != 1) return false;
    const Frame & f = s.f[0];
    const Node & n = g.nodes[f.node];
    if (n.k == K_LIT) return g.tries[n.trie].n[f.a].end;
    if (n.k == K_INT || n.k == K_NUM) return f.phase == 2 || f.phase == 3 || f.phase == 5;
    return false;
}

inline bool feed_str(const Grammar & g, State & s, const std::string & bytes, size_t from = 0) {
    for (size_t i = from; i < bytes.size(); ++i) if (!feed(g, s, (unsigned char)bytes[i])) return false;
    return true;
}

// ------------------------------------------------------------------ shortest completion
// With a token budget (Constraint::begin_reply(max_tokens)) every candidate token must leave room for the shortest
// way to finish the value: a long string is then cut and closed in time, missing array items and properties get
// their smallest values. These count those bytes (every byte has a one-byte token in a byte-complete vocabulary).
// bytes that finish the top frame from where it is (0 = it is complete; its parent goes on)
inline int finish_len(const Grammar & g, const State & s) {
    const Frame & f = s.f[s.depth - 1];
    const Node & n = g.nodes[f.node];
    const auto & ml = g.minlen;
    auto props_from = [&](size_t k) {   // ",key:value" for properties k.., then "}"
        int r = 1;
        for (; k < n.keys.size(); ++k) r += 1 + (int)n.keys[k].size() + ml[n.vals[k]];
        return r;
    };
    auto items_from = [&](int have) { return std::max(0, n.min_items - have) * (1 + ml[std::max(0, n.item)]) + 1; };   // ",item"s, "]"
    switch (n.k) {
        case K_LIT: return g.tries[n.trie].dist[f.a];
        case K_STRING:
            if (f.phase == 0) return ml[f.node];
            if (f.phase == 1) return (f.b & 0xFF) + std::max(0, n.min_len - f.a) + 1;
            return (f.phase == 2 ? 1 : f.b) + std::max(0, n.min_len - f.a - 1) + 1;   // escape, then the quote
        case K_INT: case K_NUM: return f.phase == 0 || f.phase == 1 || f.phase == 4 ? 1 : 0;
        case K_ARRAY:
            switch (f.phase) {
                case 0: return ml[f.node];
                case 1: return n.min_items == 0 ? 1 : ml[n.item] + items_from(1);
                case 2: return items_from(f.b);
                default: return ml[n.item] + items_from(f.b + 1);
            }
        case K_OBJECT:
            switch (f.phase) {
                case 0: return ml[f.node];
                case 1: return (int)n.keys[f.b].size() - f.a + ml[n.vals[f.b]] + props_from(f.b + 1);
                case 2: return ml[n.vals[f.b]] + props_from(f.b + 1);
                case 3: return props_from(f.b);
                default: return 1;
            }
    }
    return 0;
}
inline int completion_len(const Grammar & g, State s) {
    int len = 0;
    while (!s.done && s.depth > 0) { len += finish_len(g, s); child_done(g, s); }
    return len;
}

// ------------------------------------------------------------------ vocabulary
// A control / special token by its text: <|...|>, <start_of_turn>, </think>, <unused12>, [multimodal] ...
// (engines whose tokenizer knows token types pass those instead).
inline bool looks_special(const std::string & t) {
    if (t.size() < 3) return false;
    const char o = t.front(), cl = t.back();
    if (!((o == '<' && cl == '>') || (o == '[' && cl == ']'))) return false;
    for (size_t i = 1; i + 1 < t.size(); ++i) {
        const unsigned char c = (unsigned char)t[i];
        if (!(isalnum(c) || c == '_' || c == '|' || c == '/' || c == '-' || c == ':' || c == '.')) return false;
    }
    return true;
}

struct Vocab {
    std::vector<std::string> bytes;   // per token id: its bytes in the output ("" = never allowed)
    std::vector<uint8_t> plain;       // bytes are plain string content: no '"', '\\', control byte, whole UTF-8
    std::vector<int> cps;             // code points of a plain token
    std::vector<int> by_first[256];
    std::vector<int> eog;
    bool ready = false;

    // piece(id): the token's output bytes; special(id): never generated under a grammar (EOG is handled apart)
    void build(int n, const std::function<std::string(int)> & piece, const std::function<bool(int)> & special,
               const std::vector<int> & eog_ids) {
        bytes.assign(n, std::string());
        plain.assign(n, 0);
        cps.assign(n, 0);
        for (auto & v : by_first) v.clear();
        eog = eog_ids;
        for (int i = 0; i < n; ++i) {
            if (special(i) || std::find(eog.begin(), eog.end(), i) != eog.end()) continue;
            std::string b = piece(i);
            if (b.empty()) continue;
            int cp = 0, due = 0;
            unsigned char lead = 0;
            bool ok = true;
            for (unsigned char c : b) {
                if (due) {
                    if (lead ? !utf8_first_ok(lead, c) : (c & 0xC0) != 0x80) { ok = false; break; }
                    --due; lead = 0; continue;
                }
                if (c == '"' || c == '\\' || c < 0x20) { ok = false; break; }
                if (c >= 0x80) {
                    if (!(due = utf8_need(c))) { ok = false; break; }
                    lead = c;
                }
                ++cp;
            }
            if (ok && due == 0) { plain[i] = 1; cps[i] = cp; }
            by_first[(unsigned char)b[0]].push_back(i);
            bytes[i] = std::move(b);
        }
        ready = true;
    }
};

// ------------------------------------------------------------------ what an engine uses
class Constraint {
public:
    // The text after "/grammar ": "off" | "choices <JSON array of strings>" | "json <schema>".
    // Returns false with *msg = the error (nothing armed); true with *msg = a one-line summary.
    bool command(const std::string & arg_in, std::string * msg) {
        std::string arg = arg_in;
        while (!arg.empty() && (arg.back() == ' ' || arg.back() == '\r' || arg.back() == '\n')) arg.pop_back();
        size_t i = 0;
        while (i < arg.size() && arg[i] == ' ') ++i;
        size_t j = arg.find(' ', i);
        const std::string kw = arg.substr(i, j == std::string::npos ? std::string::npos : j - i);
        const std::string rest = j == std::string::npos ? "" : arg.substr(j + 1);
        if (kw == "off") { off(); *msg = "off"; return true; }
        JV v;
        std::string err;
        if (!parse_json(rest, v, &err)) { *msg = "bad JSON: " + err; return false; }
        Grammar g;
        if (kw == "choices") {
            if (v.t != JV::ARR || v.a.empty()) { *msg = "choices needs a non-empty JSON array of strings"; return false; }
            std::vector<std::string> lits;
            for (const auto & x : v.a) {
                if (x.t != JV::STR) { *msg = "choices needs a non-empty JSON array of strings"; return false; }
                lits.push_back(x.s);
            }
            g.root = g.lit_node(lits);
            g.finish();
            g.what = "choices";
            *msg = "choices (" + std::to_string(lits.size()) + ")";
        } else if (kw == "json") {
            g.root = g.compile(v, &err);
            if (g.root < 0) { *msg = "unsupported schema: " + err; return false; }
            g.finish();
            g.what = "json";
            *msg = "json";
        } else { *msg = "unknown grammar \"" + kw + "\" (choices, json, off)"; return false; }
        g_ = std::move(g);
        armed_ = true; live_ = false;
        return true;
    }
    void off() { armed_ = live_ = false; }
    bool armed() const { return armed_; }   // a grammar waits for the next reply
    bool live() const { return live_; }     // this reply is constrained

    // At the start of a reply: the armed grammar (if any) becomes live. Returns live(). max_tokens = the most
    // tokens this reply may produce (-1: unknown). With it, once the budget left only just covers the shortest
    // completion, only tokens on that completion are allowed: a reply whose budget fits the shortest valid value
    // always ends valid (a string that runs long is cut and closed).
    bool begin_reply(int max_tokens = -1) {
        if (!armed_) return live_ = false;
        armed_ = false; live_ = true; dead_ = false; ended_ = false; tokens_ = 0; budget_ = max_tokens; forced_ = 0;
        mask_ms_ = 0; masks_ = 0;
        st_ = State();
        push(g_, st_, g_.root);
        return true;
    }

    // Mask logits[0..n) in place: tokens that cannot come next -> -inf. vocab must be ready. Returns the number of
    // allowed tokens (EOG included). If nothing at all fits (cannot happen with a byte-complete vocabulary), only
    // EOG is allowed, so the reply ends.
    int mask(float * logits, int n, const Vocab & V) {
        const auto t0 = std::chrono::steady_clock::now();
        allowed_.assign(n, 0);
        const int nv = std::min(n, (int)V.bytes.size());
        int cnt = 0;
        // token budget: after a token, the shortest completion must fit in the tokens left (room)
        const int room = budget_ < 0 ? INT_MAX : budget_ - tokens_ - 1;
        bool cut = false;
        auto fits = [&](const State & after) {
            if (budget_ < 0) return true;
            const bool ok = completion_len(g_, after) <= room;
            cut |= !ok;
            return ok;
        };
        if (!st_.done && !dead_) {
            const Frame * top = st_.depth > 0 ? &st_.f[st_.depth - 1] : nullptr;
            const Node * tn = top ? &g_.nodes[top->node] : nullptr;
            if (tn && tn->k == K_STRING && top->phase == 1 && top->b == 0) {
                // free string content: plain tokens that fit the length bound pass without being fed
                // plain content never lengthens the completion: it shrinks only by the minLength padding it covers
                const int left = tn->max_len < 0 ? INT_MAX : tn->max_len - top->a;
                const int pad = std::max(0, tn->min_len - top->a);
                const int comp = budget_ < 0 ? 0 : completion_len(g_, st_);
                State tmp;
                for (int t = 0; t < nv; ++t) {
                    if (V.plain[t]) {
                        if (V.cps[t] > left) continue;
                        if (budget_ >= 0 && comp - std::min(V.cps[t], pad) > room) { cut = true; continue; }
                        allowed_[t] = 1; ++cnt;
                        continue;
                    }
                    if (V.bytes[t].empty()) continue;
                    tmp = st_;
                    if (feed_str(g_, tmp, V.bytes[t]) && fits(tmp)) { allowed_[t] = 1; ++cnt; }
                }
            } else {
                State first, tmp;
                for (int c = 0; c < 256; ++c) {
                    if (V.by_first[c].empty()) continue;
                    first = st_;
                    if (!feed(g_, first, (unsigned char)c)) continue;
                    for (int t : V.by_first[c]) {
                        if (t >= nv) continue;
                        tmp = first;
                        if (feed_str(g_, tmp, V.bytes[t], 1) && fits(tmp)) { allowed_[t] = 1; ++cnt; }
                    }
                }
            }
        }
        if (cnt == 0 || can_end(g_, st_)) {
            if (cnt == 0 && !can_end(g_, st_)) dead_ = true;
            for (int t : V.eog) if (t >= 0 && t < n) { allowed_[t] = 1; ++cnt; }
        }
        if (cut) ++forced_;
        const float ninf = -INFINITY;
        for (int t = 0; t < n; ++t) if (!allowed_[t]) logits[t] = ninf;
        mask_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++masks_;
        return cnt;
    }

    // the token that was picked (after mask)
    void accept(int tok, const Vocab & V) {
        ++tokens_;
        if (std::find(V.eog.begin(), V.eog.end(), tok) != V.eog.end()) { ended_ = true; return; }
        if (tok < 0 || tok >= (int)V.bytes.size() || !feed_str(g_, st_, V.bytes[tok])) dead_ = true;
    }
    // the value is complete (nothing more is needed)
    bool complete() const { return !dead_ && can_end(g_, st_); }
    // nothing but EOG can follow (the engine may stop without sampling it)
    bool finished() const { return dead_ || st_.done; }

    // At the end of the reply: the status line for stderr ("GRAMMAR_DONE ok json, 23 tokens" or
    // "GRAMMAR_DONE incomplete json (reply stopped early)"); the grammar is dropped.
    std::string end_reply() {
        char t[64];
        snprintf(t, sizeof t, ", mask %.2f ms/token", masks_ ? mask_ms_ / masks_ : 0.0);
        std::string r = !live_ ? "" : complete() ? "GRAMMAR_DONE ok " + g_.what + ", " + std::to_string(tokens_) + " tokens" + t +
                                                   (forced_ ? " (cut to fit the token budget)" : "")
                                                  : "GRAMMAR_DONE incomplete " + g_.what + (dead_ ? " (dead end)" : " (reply stopped early)") + t;
        live_ = false;
        return r;
    }

    const State & state() const { return st_; }       // (tests, diagnostics)
    const Grammar & grammar() const { return g_; }

private:
    Grammar g_;
    State st_;
    bool armed_ = false, live_ = false, dead_ = false, ended_ = false;
    int tokens_ = 0, budget_ = -1, forced_ = 0, masks_ = 0;
    double mask_ms_ = 0;
    std::vector<uint8_t> allowed_;
};

}  // namespace nnopt_grammar
