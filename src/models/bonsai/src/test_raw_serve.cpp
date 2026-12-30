// Host test for raw_serve.h (the --raw warm chat mode): framing, stop strings, Stop byte, context
// limit and KV-prefix reuse, against a fake model and a byte tokenizer. No OpenCL, no weights.
//   ./scripts/test_raw_serve.sh
#include "raw_serve.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++failures; } \
    } while (0)

// One token per byte (id = byte + 1); id 0 is the end token. "<E>" encodes to the end token so a
// prompt can carry it the way a real template carries <|im_end|>.
struct ByteTok {
    std::vector<int> encode(const std::string& s) const {
        std::vector<int> v;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s.compare(i, 3, "<E>") == 0) { v.push_back(0); i += 2; continue; }
            v.push_back((unsigned char)s[i] + 1);
        }
        return v;
    }
    std::string decode(const std::vector<int>& ids) const {
        std::string s;
        for (int id : ids) s += id == 0 ? std::string("<E>") : std::string(1, (char)(id - 1));
        return s;
    }
};

// Replies with `script` one byte per decode step, then the end token.
struct FakeModel {
    std::string script;
    size_t next = 0;
    int prompt_first_pos = -1, prompt_fed = 0, decode_steps = 0;
    std::vector<int> kv;   // token at each position, as the model saw it
    void prompt_begin() { prompt_first_pos = -1; prompt_fed = 0; }
    int read_prompt(const int* t, int n, int pos) {
        if (prompt_first_pos < 0) prompt_first_pos = pos;
        const int took = std::min(n, 3);   // chunked, like the batched prefill
        for (int i = 0; i < took; ++i) put(pos + i, t[i]);
        prompt_fed += took;
        return took;
    }
    void prompt_end() {}
    void forward(int t, int pos) { put(pos, t); ++decode_steps; }
    int read_token() { return next < script.size() ? (unsigned char)script[next++] + 1 : 0; }
    void pace(double) {}
    void put(int pos, int t) {
        if ((int)kv.size() <= pos) kv.resize(pos + 1, -1);
        kv[pos] = t;
    }
};

static std::string run_capture(FakeModel& m, const raw::Request& rq, std::vector<int>& cached,
                               raw::Result& res, int ctx = 4096,
                               std::function<bool()> stop = [] { return false; }) {
    FILE* f = tmpfile();
    ByteTok tok;
    res = raw::run(m, tok, 0, ctx, rq, cached, stop, f);
    raw::write_end(f, res);
    fflush(f);
    rewind(f);
    std::string out;
    int c;
    while ((c = fgetc(f)) != EOF) out += (char)c;
    fclose(f);
    return out;
}

static std::string body(const std::string& wire) { return wire.substr(0, wire.find('\x1e')); }
static std::string trailer(const std::string& wire) { return wire.substr(wire.find('\x1e') + 1); }

static void test_eos_and_trailer() {
    FakeModel m; m.script = "Hello";
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "<u>hi<a>";
    const std::string w = run_capture(m, rq, cached, r);
    CHECK(body(w) == "Hello");
    CHECK(r.end == raw::End::EOS);
    CHECK(r.produced == 5);
    CHECK(trailer(w).rfind("RAW_END eos prompt=8 reused=0 gen=5 ", 0) == 0);
    CHECK(trailer(w).back() == '\n');
    // KV holds prompt + reply tokens (the end token is never fed).
    CHECK(cached.size() == 8 + 5 - 1 + 1);
}

static void test_stop_string_split_over_tokens() {
    FakeModel m; m.script = "call <tool_call>{\"x\":1}";
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "p"; rq.stops = {"</tool_call>", "<tool_call>"};
    const std::string w = run_capture(m, rq, cached, r);
    CHECK(body(w) == "call ");
    CHECK(r.end == raw::End::STOP);
}

static void test_partial_stop_prefix_flushed_at_end() {
    FakeModel m; m.script = "a <tool";   // looks like the start of a stop string, then ends
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "p"; rq.stops = {"<tool_call>"};
    const std::string w = run_capture(m, rq, cached, r);
    CHECK(body(w) == "a <tool");
    CHECK(r.end == raw::End::EOS);
}

static void test_max_tokens() {
    FakeModel m; m.script = "abcdefgh";
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "p"; rq.max_tok = 3;
    const std::string w = run_capture(m, rq, cached, r);
    CHECK(body(w) == "abc");
    CHECK(r.end == raw::End::MAX);
}

static void test_user_stop() {
    FakeModel m; m.script = "abcdefgh";
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "p";
    int calls = 0;
    const std::string w = run_capture(m, rq, cached, r, 4096, [&] { return ++calls > 3; });
    CHECK(r.end == raw::End::USER);
    CHECK(trailer(w).rfind("RAW_END user ", 0) == 0);
    CHECK(body(w).size() < 8);
}

static void test_kv_reuse_when_prompt_extends() {
    FakeModel m; m.script = "ok";
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "<s>sys<u>one<a>";
    run_capture(m, rq, cached, r);
    // Next turn = previous prompt + reply + end token + new turn.
    FakeModel m2 = m; m2.script = "two"; m2.next = 0;
    raw::Request rq2; rq2.prompt = "<s>sys<u>one<a>ok<E><u>2<a>";
    const std::string w = run_capture(m2, rq2, cached, r);
    CHECK(body(w) == "two");
    // Reused: the prompt (15) + "ok" ("k" was fed when "<E>" was produced? no: the end token is
    // never fed, so the KV holds prompt + "o" + "k").
    CHECK(r.reused == 17);
    CHECK(m2.prompt_first_pos == 17);
    // Every position the model holds equals the new prompt's token there.
    ByteTok tok;
    auto ids = tok.encode(rq2.prompt);
    for (size_t i = 0; i + 1 < ids.size(); ++i) CHECK(m2.kv[i] == ids[i]);
}

static void test_kv_reuse_divergent_prompt() {
    FakeModel m; m.script = "x";
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "abcdef";
    run_capture(m, rq, cached, r);
    raw::Request rq2; rq2.prompt = "abXdefgh";
    FakeModel m2 = m; m2.next = 0;
    run_capture(m2, rq2, cached, r);
    CHECK(r.reused == 2);
    CHECK(m2.prompt_first_pos == 2);
}

static void test_same_prompt_twice_feeds_last_token() {
    FakeModel m; m.script = "";
    std::vector<int> cached; raw::Result r;
    raw::Request rq; rq.prompt = "abc";
    run_capture(m, rq, cached, r);
    run_capture(m, rq, cached, r);
    CHECK(r.reused == 2);   // the last prompt token is always fed so there are logits to read
}

static void test_context_full() {
    FakeModel m; m.script = "abcdefgh";
    std::vector<int> cached = {1, 2, 3}; raw::Result r;
    raw::Request rq; rq.prompt = "0123456789";
    const std::string w = run_capture(m, rq, cached, r, 10);
    CHECK(r.end == raw::End::CTX);
    CHECK(body(w).empty());
    CHECK(cached.size() == 3);   // left as it was
    FakeModel m2; m2.script = "abcdefgh";
    std::vector<int> c2; raw::Request rq2; rq2.prompt = "01234567";
    const std::string w2 = run_capture(m2, rq2, c2, r, 10);
    CHECK(r.end == raw::End::CTX);
    CHECK(body(w2) == "abc");   // positions 7, 8, 9 fill the window
}

static void test_empty_prompt() {
    FakeModel m; std::vector<int> cached; raw::Result r; raw::Request rq;
    const std::string w = run_capture(m, rq, cached, r);
    CHECK(r.end == raw::End::BAD);
    CHECK(trailer(w).rfind("RAW_END bad ", 0) == 0);
}

static void test_read_request() {
    FILE* f = tmpfile();
    const std::string stop2 = "\n\nUser:";
    const std::string prompt = "<|im_start|>user\nhi\n<|im_end|>";
    std::string wire = "\x18\n";   // a late Stop byte is skipped
    wire += "RAW 256 0.6 40 0.95 1.1 2 " + std::to_string(prompt.size()) + "\n";
    wire += "12\n</tool_call>";
    wire += std::to_string(stop2.size()) + "\n" + stop2;
    wire += prompt;
    wire += "RAW 0 0 0 0 0 0 3\nabc";
    wire += "GEN 1 2 3\n";
    fwrite(wire.data(), 1, wire.size(), f);
    rewind(f);
    raw::Request rq;
    CHECK(raw::read_request(f, rq));
    CHECK(rq.max_tok == 256 && rq.top_k == 40);
    CHECK(rq.stops.size() == 2 && rq.stops[0] == "</tool_call>" && rq.stops[1] == stop2);
    CHECK(rq.prompt == prompt);
    CHECK(raw::read_request(f, rq));
    CHECK(rq.prompt == "abc" && rq.stops.empty() && rq.max_tok == 0);
    CHECK(!raw::read_request(f, rq));   // a GEN frame in raw mode ends the loop
    CHECK(!raw::read_request(f, rq));   // EOF
    fclose(f);
}

int main() {
    test_eos_and_trailer();
    test_stop_string_split_over_tokens();
    test_partial_stop_prefix_flushed_at_end();
    test_max_tokens();
    test_user_stop();
    test_kv_reuse_when_prompt_extends();
    test_kv_reuse_divergent_prompt();
    test_same_prompt_twice_feeds_last_token();
    test_context_full();
    test_empty_prompt();
    test_read_request();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("raw_serve: all tests passed\n");
    return 0;
}
