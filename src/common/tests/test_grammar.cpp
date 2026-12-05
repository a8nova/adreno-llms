// Host tests for src/common/nnopt_grammar.h (no GPU, no model weights).
//
//   1. matcher unit cases: strings that must / must not match a grammar
//   2. random walks: generate replies token by token through mask() + accept() with random scores and check
//      that every finished reply is exactly a choice / valid JSON of the schema
//   3. optional: the same random walks over a real engine vocabulary (build with -DVOCAB_BONSAI / _LFM / _GEMMA
//      and the model's tokenizer.cpp; pass the tokenizer file as argv[1]). See run_tests.sh.
//
// Exit 0 = all pass.
#include "nnopt_grammar.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#if defined(VOCAB_BONSAI) || defined(VOCAB_LFM) || defined(VOCAB_GEMMA)
#include "tokenizer.h"
#endif

using namespace nnopt_grammar;

static int g_fail = 0, g_pass = 0;
static double g_mask_ms = 0, g_mask_max = 0; static long g_masks = 0;   // mask() cost over the walks
#define CHECK(cond, ...) do { if (cond) ++g_pass; else { ++g_fail; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

// does the whole string match (and end) the grammar?
static bool matches(const std::string & cmd, const std::string & text) {
    Constraint c;
    std::string msg;
    if (!c.command(cmd, &msg)) { fprintf(stderr, "command failed: %s: %s\n", cmd.c_str(), msg.c_str()); return false; }
    // drive the matcher directly through a vocabulary of single bytes (+ EOG id 256)
    static Vocab V;
    if (!V.ready) V.build(257, [](int i) { return i < 256 ? std::string(1, (char)i) : std::string(); }, [](int) { return false; }, {256});
    c.begin_reply();
    std::vector<float> lg(257);
    for (unsigned char ch : text) {
        std::fill(lg.begin(), lg.end(), 0.f);
        c.mask(lg.data(), 257, V);
        if (std::isinf(lg[ch])) return false;
        c.accept(ch, V);
    }
    std::fill(lg.begin(), lg.end(), 0.f);
    c.mask(lg.data(), 257, V);
    return !std::isinf(lg[256]) && c.complete();
}

// ---- schema validator for the random walks (the subset nnopt_grammar supports)
static bool valid(const JV & s, const JV & v) {
    if (const JV * e = s.get("enum")) {
        for (const auto & x : e->a) if (json_dump(x) == json_dump(v)) return true;
        return false;
    }
    if (const JV * c = s.get("const")) return json_dump(*c) == json_dump(v);
    std::string type = s.get("type") ? s.get("type")->s : s.get("properties") ? "object" : "array";
    auto num = [&](const char * k, int d) { const JV * x = s.get(k); return x ? (int)x->n : d; };
    if (type == "string") {
        if (v.t != JV::STR) return false;
        int cp = 0;
        for (unsigned char ch : v.s) if ((ch & 0xC0) != 0x80) ++cp;
        return cp >= num("minLength", 0) && (num("maxLength", -1) < 0 || cp <= num("maxLength", -1));
    }
    if (type == "integer") return v.t == JV::NUM && v.num_text.find_first_of(".eE") == std::string::npos;
    if (type == "number") return v.t == JV::NUM;
    if (type == "boolean") return v.t == JV::BOOL;
    if (type == "null") return v.t == JV::NUL;
    if (type == "array") {
        if (v.t != JV::ARR) return false;
        if ((int)v.a.size() < num("minItems", 0) || (num("maxItems", -1) >= 0 && (int)v.a.size() > num("maxItems", -1))) return false;
        for (const auto & x : v.a) if (!valid(*s.get("items"), x)) return false;
        return true;
    }
    if (type == "object") {
        if (v.t != JV::OBJ) return false;
        const JV * p = s.get("properties");
        const size_t np = p ? p->o.size() : 0;
        if (v.o.size() != np) return false;
        for (size_t i = 0; i < np; ++i)
            if (v.o[i].first != p->o[i].first || !valid(p->o[i].second, v.o[i].second)) return false;
        return true;
    }
    return false;
}

// One reply through mask()/accept() with random scores. Structural tokens get a boost after a while so replies end.
static std::string walk(Constraint & c, const Vocab & V, int n, std::mt19937 & rng, bool * ended, int max_steps = 400,
                        bool boost_end = true) {
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<float> lg(n);
    std::string out;
    *ended = false;
    c.begin_reply(max_steps);
    for (int step = 0; step < max_steps; ++step) {
        for (int t = 0; t < n; ++t) lg[t] = u(rng);
        // prefer ending strings / containers / the reply as the walk goes on (budget walks: never)
        const float boost = boost_end && step > 6 ? 0.25f * (step - 6) : 0.f;
        for (int t = 0; t < n && t < (int)V.bytes.size(); ++t)
            if (V.bytes[t].find_first_of("\"]},") != std::string::npos) lg[t] += boost;
        for (int t : V.eog) if (t < n) lg[t] += boost;
        const auto t0 = std::chrono::steady_clock::now();
        const int cnt = c.mask(lg.data(), n, V);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        g_mask_ms += ms; g_mask_max = std::max(g_mask_max, ms); ++g_masks;
        if (ms > 20 && getenv("GRAMMAR_SLOW")) {
            const State & st = c.state();
            const Frame & f = st.f[std::max(0, st.depth - 1)];
            fprintf(stderr, "slow mask %.1f ms: depth %d kind %d phase %d a %d b %d sp %d allowed %d, so far: %s\n", ms, st.depth,
                    (int)c.grammar().nodes[f.node].k, f.phase, f.a, f.b, (int)st.sp, cnt, out.c_str());
        }
        if (cnt == 0) break;
        int best = 0;
        for (int t = 1; t < n; ++t) if (lg[t] > lg[best]) best = t;
        if (std::find(V.eog.begin(), V.eog.end(), best) != V.eog.end()) { c.accept(best, V); *ended = true; break; }
        c.accept(best, V);
        out += V.bytes[best];
    }
    return out;
}

static const char * kSchemas[] = {
    R"({"type":"object","properties":{"label":{"enum":["apply","skip","maybe"]},"score":{"type":"integer"},"remote":{"type":"boolean"}}})",
    R"({"type":"object","properties":{"title":{"type":"string","maxLength":40},"tags":{"type":"array","items":{"type":"string","maxLength":12},"maxItems":4}}})",
    R"({"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"},"ok":{"type":"boolean"}}},"minItems":1,"maxItems":3})",
    R"({"type":"object","properties":{"fit":{"type":"number"},"why":{"type":"string","minLength":1,"maxLength":60},"next":{"const":"done"}}})",
    R"({"type":"object","properties":{"field":{"type":"string"},"value":{"type":"string","maxLength":30},"confidence":{"enum":[0,1,2,3]},"notes":{"type":"null"}}})",
    R"({"type":"object","properties":{}})",
    R"({"type":"string","maxLength":25})",
    R"({"type":"integer"})",
};
static const char * kChoices[] = {
    R"(["yes","no"])",
    R"(["apply","skip","maybe later","maybe"])",
    R"(["Greenhouse","Lever","Ashby","other"])",
    R"(["route_search","route_rank","route_fill_form","route_none"])",
    R"(["é","日本語","emoji 🙂"])",
};

static void random_walks(const Vocab & V, int n, const char * label, int per = 25) {
    std::mt19937 rng(1234);
    g_mask_ms = g_mask_max = 0; g_masks = 0;
    int ok = 0, total = 0, ended = 0;
    for (const char * ch : kChoices) {
        JV arr; std::string err;
        parse_json(ch, arr, &err);
        for (int i = 0; i < per; ++i) {
            Constraint c; std::string msg;
            c.command(std::string("choices ") + ch, &msg);
            bool e;
            const std::string out = walk(c, V, n, rng, &e);
            bool in = false;
            for (const auto & x : arr.a) in |= x.s == out;
            ++total; ended += e; ok += e && in && c.complete();
            CHECK(e && in, "[%s] choices %s gave \"%s\" (ended %d)", label, ch, out.c_str(), (int)e);
        }
    }
    for (const char * sc : kSchemas) {
        JV schema; std::string err;
        parse_json(sc, schema, &err);
        for (int i = 0; i < per; ++i) {
            Constraint c; std::string msg;
            CHECK(c.command(std::string("json ") + sc, &msg), "[%s] schema rejected: %s", label, msg.c_str());
            bool e;
            const std::string out = walk(c, V, n, rng, &e, 2000);
            JV v;
            const bool parsed = parse_json(out, v, &err);
            const bool good = e && parsed && valid(schema, v);
            ++total; ended += e; ok += good;
            CHECK(good, "[%s] json %s gave %s (ended %d, parsed %d)", label, sc, out.c_str(), (int)e, (int)parsed);
            if (i == 0) printf("  [%s] %s\n      -> %s\n", label, sc, out.c_str());
        }
    }
    // budget walks: no preference for ending, budget = shortest value + 0..40 tokens; the forced completion must
    // still close every reply validly
    int bok = 0, btotal = 0;
    for (const char * sc : kSchemas) {
        JV schema; std::string err;
        parse_json(sc, schema, &err);
        Grammar g; g.root = g.compile(schema, &err); g.finish();
        const int need = g.minlen[g.root];
        for (int i = 0; i < per; ++i) {
            Constraint c; std::string msg;
            c.command(std::string("json ") + sc, &msg);
            bool e;
            const std::string out = walk(c, V, n, rng, &e, need + (int)(rng() % 41), false);
            JV v;
            const bool good = c.complete() && parse_json(out, v, &err) && valid(schema, v);
            ++btotal; bok += good;
            CHECK(good, "[%s] budget walk json %s gave %s", label, sc, out.c_str());
            if (i == 1 && sc == kSchemas[1]) printf("  [%s] budget %s: %s\n", label, c.end_reply().c_str(), out.c_str());
        }
    }
    printf("[%s] budget walks: %d/%d valid\n", label, bok, btotal);
    printf("[%s] random walks: %d/%d valid (%d ended), vocab %d; mask() mean %.3f ms, max %.2f ms over %ld steps\n", label, ok,
           total, ended, n, g_masks ? g_mask_ms / g_masks : 0.0, g_mask_max, g_masks);
}

static void unit_cases() {
    // choices
    CHECK(matches(R"(choices ["yes","no"])", "yes"), "yes");
    CHECK(matches(R"(choices ["yes","no"])", "no"), "no");
    CHECK(!matches(R"(choices ["yes","no"])", "ye"), "prefix only");
    CHECK(!matches(R"(choices ["yes","no"])", "yess"), "too long");
    CHECK(!matches(R"(choices ["yes","no"])", " yes"), "leading space");
    CHECK(matches(R"(choices ["maybe","maybe later"])", "maybe"), "prefix choice");
    CHECK(matches(R"(choices ["maybe","maybe later"])", "maybe later"), "longer choice");
    CHECK(matches(R"(choices ["","x"])", ""), "empty choice");
    CHECK(matches(R"(choices ["say \"hi\"\n"])", "say \"hi\"\n"), "escaped choice");
    // scalars
    CHECK(matches(R"(json {"type":"integer"})", "0"), "0");
    CHECK(matches(R"(json {"type":"integer"})", "-42"), "-42");
    CHECK(!matches(R"(json {"type":"integer"})", "042"), "leading zero");
    CHECK(!matches(R"(json {"type":"integer"})", "-"), "lone minus");
    CHECK(!matches(R"(json {"type":"integer"})", "1.5"), "int no fraction");
    CHECK(!matches(R"(json {"type":"integer"})", "1234567890123456"), "16 digits");
    CHECK(matches(R"(json {"type":"number"})", "1.5"), "number");
    CHECK(matches(R"(json {"type":"number"})", "-0.25"), "neg number");
    CHECK(!matches(R"(json {"type":"number"})", "1."), "dangling dot");
    CHECK(matches(R"(json {"type":"boolean"})", "false"), "false");
    CHECK(!matches(R"(json {"type":"boolean"})", "fals"), "fals");
    CHECK(matches(R"(json {"type":"null"})", "null"), "null");
    CHECK(matches(R"(json {"type":"string"})", "\"a\\\"b\\u00e9\""), "escapes");
    CHECK(matches(R"(json {"type":"string"})", "\"日本\""), "utf8");
    CHECK(!matches(R"(json {"type":"string"})", "\"a\nb\""), "raw newline");
    CHECK(!matches(R"(json {"type":"string"})", "\"\xff\""), "bad utf8");
    CHECK(!matches(R"(json {"type":"string"})", "\"\xe6\x97\""), "cut utf8");
    CHECK(!matches(R"(json {"type":"string"})", "\"\xe0\x80\x80\""), "overlong utf8");
    CHECK(!matches(R"(json {"type":"string"})", "\"\xed\xa0\x80\""), "utf8 surrogate");
    {   // the shortest-value lengths match the shortest texts
        Grammar g; JV v; std::string e;
        parse_json(R"({"type":"object","properties":{"a":{"type":"array","items":{"enum":["xy","z"]},"minItems":2},"b":{"type":"string","minLength":3}}})", v, &e);
        g.root = g.compile(v, &e); g.finish();
        CHECK(g.minlen[g.root] == (int)std::string(R"({"a":["z","z"],"b":"aaa"})").size(), "minlen %d", g.minlen[g.root]);
        State st; push(g, st, g.root);
        CHECK(completion_len(g, st) == g.minlen[g.root], "completion_len at start");
    }
    CHECK(matches(R"(json {"type":"string","maxLength":3})", "\"日本語\""), "maxLength code points");
    CHECK(!matches(R"(json {"type":"string","maxLength":3})", "\"abcd\""), "maxLength");
    CHECK(!matches(R"(json {"type":"string","minLength":2})", "\"a\""), "minLength");
    // enum / const
    CHECK(matches(R"(json {"enum":["a","b",3,true,null]})", "\"b\""), "enum str");
    CHECK(matches(R"(json {"enum":["a","b",3,true,null]})", "3"), "enum num");
    CHECK(matches(R"(json {"enum":["a","b",3,true,null]})", "null"), "enum null");
    CHECK(!matches(R"(json {"enum":["a","b"]})", "\"c\""), "enum miss");
    CHECK(matches(R"(json {"const":"x"})", "\"x\""), "const");
    // containers
    const std::string obj = R"(json {"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"array","items":{"type":"boolean"},"maxItems":2}}})";
    CHECK(matches(obj, R"({"a":1,"b":[true,false]})"), "object");
    CHECK(matches(obj, R"({"a": 1, "b": []})"), "object with single spaces");
    CHECK(!matches(obj, R"({"a":  1,"b":[]})"), "two spaces");
    CHECK(!matches(obj, R"({ "a":1,"b":[]})"), "space after {");
    CHECK(!matches(obj, R"({"b":[],"a":1})"), "wrong order");
    CHECK(!matches(obj, R"({"a":1})"), "missing property");
    CHECK(!matches(obj, R"({"a":1,"b":[true,true,true]})"), "maxItems");
    CHECK(!matches(obj, R"({"a":1,"b":[]}x)"), "trailing");
    CHECK(matches(R"(json {"type":"object","properties":{}})", "{}"), "empty object");
    CHECK(matches(R"(json {"type":"array","items":{"type":"integer"},"minItems":1})", "[1,-2,30]"), "int array");
    CHECK(!matches(R"(json {"type":"array","items":{"type":"integer"},"minItems":1})", "[]"), "minItems");
    CHECK(matches(R"(json {"type":"object","properties":{"k\"q":{"type":"null"}}})", R"({"k\"q":null})"), "escaped key");
    // commands
    Constraint c; std::string m;
    CHECK(!c.command("json {\"type\":[\"string\",\"null\"]}", &m), "type union rejected");
    CHECK(!c.command("json {\"anyOf\":[]}", &m), "anyOf rejected");
    CHECK(!c.command("choices []", &m), "empty choices rejected");
    CHECK(!c.command("choices [1]", &m), "non-string choices rejected");
    CHECK(!c.command("json {bad", &m), "bad json rejected");
    CHECK(!c.command("regex .*", &m), "unknown kind rejected");
    CHECK(c.command("choices [\"a\"]", &m) && c.armed(), "armed");
    CHECK(c.command("off", &m) && !c.armed(), "off");
    // one reply only
    Vocab V; V.build(257, [](int i) { return i < 256 ? std::string(1, (char)i) : std::string(); }, [](int) { return false; }, {256});
    c.command("choices [\"a\"]", &m);
    CHECK(c.begin_reply(), "live on first reply");
    c.end_reply();
    CHECK(!c.begin_reply(), "not live on the second reply");
}

// a synthetic vocabulary with multi-byte tokens like a real BPE one (bytes + common merges + specials)
static void synthetic_vocab(Vocab & V, int & n) {
    std::vector<std::string> toks;
    for (int b = 0; b < 256; ++b) toks.push_back(std::string(1, (char)b));
    const char * merges[] = {"{\"", "\":", "\": ", "\",", "\", \"", "\"}", "\"]", "[\"", "true", "false", "null", "apply", "skip",
                             "maybe", " later", "yes", "no", "123", "45", "0.", "\\n", "\\\"", "\\u00", "Green", "house", "Lever",
                             "Ashby", "route_", "search", "rank", "fill_form", "none", "label", "score", "remote", "title", "tags",
                             "日本", "語", "é", "\xf0\x9f", "\x99\x82", "emoji ", "the ", " the", "ing", "tion", "},{", "}]", "]}"};
    for (const char * m : merges) toks.push_back(m);
    toks.push_back("<|im_end|>");   // special (EOG)
    toks.push_back("<|im_start|>"); // special
    n = (int)toks.size();
    const int eog = n - 2;
    V.build(n, [&](int i) { return toks[i]; }, [&](int i) { return looks_special(toks[i]); }, {eog});
}

#if defined(VOCAB_BONSAI) || defined(VOCAB_LFM) || defined(VOCAB_GEMMA)
static void real_vocab(const char * path) {
    Tokenizer tok;
    if (!tok.load(path)) { fprintf(stderr, "cannot load %s\n", path); ++g_fail; return; }
    Vocab V;
    const auto t0 = std::chrono::steady_clock::now();
#if defined(VOCAB_BONSAI)
    const int n = (int)tok.text.size();
    V.build(n, [&](int i) { return tok.piece(i); }, [&](int i) { return tok.type[i] != 1 && tok.type[i] != 6; }, tok.eog);
    const char * label = "bonsai-2-5-27b";
#elif defined(VOCAB_LFM)
    const int n = tok.vocab_size();
    V.build(n, [&](int i) { return tok.decode({i}); }, [&](int i) { return i <= 2 || looks_special(tok.decode({i})); }, {7});
    const char * label = "lfm2-5-350m";
#else
    const int n = tok.vocab_size();
    V.build(n, [&](int i) { return tok.decode({i}); }, [&](int i) { return i <= 3 || looks_special(tok.decode({i})); }, {106, 1});
    const char * label = "functiongemma-270m-it";
#endif
    printf("[%s] vocab %d built in %.0f ms\n", label, n,
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    // mask cost per state kind
    std::vector<float> lg(n, 0.f);
    for (const char * cmd : {"choices [\"apply\",\"skip\",\"maybe\"]", "json {\"type\":\"object\",\"properties\":{\"why\":{\"type\":\"string\"}}}"}) {
        Constraint c; std::string m;
        c.command(cmd, &m); c.begin_reply();
        const auto t1 = std::chrono::steady_clock::now();
        const int cnt = c.mask(lg.data(), n, V);
        printf("[%s] mask(%s first token): %d allowed, %.2f ms\n", label, cmd[0] == 'j' ? "json" : "choices", cnt,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
    }
    random_walks(V, n, label, 6);
}
#endif

int main(int argc, char ** argv) {
    unit_cases();
    printf("unit cases: %d passed, %d failed\n", g_pass, g_fail);
    Vocab V; int n;
    synthetic_vocab(V, n);
    random_walks(V, n, "synthetic");
#if defined(VOCAB_BONSAI) || defined(VOCAB_LFM) || defined(VOCAB_GEMMA)
    if (argc > 1) real_vocab(argv[1]);
#else
    (void)argc; (void)argv;
#endif
    printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
