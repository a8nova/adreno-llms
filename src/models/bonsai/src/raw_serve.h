// raw_serve.h — the RAW warm chat mode (`--raw`) for the Edgi assistant.
//
// The app renders the whole prompt itself (chat template, tool definitions, tool results) and sends
// it here as raw bytes; the engine only tokenizes, reuses its KV cache for the longest common token
// prefix with what it already holds, and streams the reply. The older modes (one-shot, `--serve`
// GEN) build the template inside the engine and are untouched by this file.
//
// Protocol (all on the child's stdin/stdout, stderr carries logs and BENCHMARK lines as before):
//
//   spawn:   <exe> raw 0 --serve --raw    (argv[1] is any word that is not a file, as for --serve;
//            --serve is ignored when --raw is given, and makes an engine built before --raw existed
//            print plain "SERVE_READY stop", so the app can tell it lacks this mode)
//   ready:   stderr line "SERVE_READY stop raw ctx=<N>"   N = context window in tokens
//   request: "RAW <maxTok> <temp> <topK> <topP> <repPen> <nStops> <promptBytes>\n"
//            then nStops times: "<len>\n" + <len> raw bytes      (one stop string each)
//            then <promptBytes> raw bytes: the fully templated prompt
//   reply:   the reply's UTF-8 bytes streamed on stdout as they are decoded (a token can end in
//            the middle of a multi-byte character; the reader must reassemble), then the byte 0x1E,
//            then ONE line:
//            "RAW_END <reason> prompt=<n> reused=<k> gen=<g> prefill_ms=<p> decode_ms=<d>\n"
//            reason: eos | stop | max | user | ctx | bad
//              eos  the model wrote its end token (not printed)
//              stop a stop string completed; the stop string and anything after it are NOT printed
//              max  maxTok tokens were written
//              user the app sent the Stop byte 0x18
//              ctx  the context window is full (also: prompt alone does not fit; nothing is read)
//              bad  empty prompt
//   stop:    write 0x18 at any time. Any other byte arriving mid-reply is taken as the next request:
//            it also ends the reply and is kept for the request loop (same rule as GEN).
//   exit:    close stdin (EOF) or send a malformed header.
//
// KV cache: the engine keeps the token at every KV position across requests. A new prompt that
// starts with the same tokens (the usual case: last prompt + reply + new turn) only reads the new
// tail. A prompt that differs earlier just reads from the first difference. Exact, not approximate.
//
// Sampling: the device model decodes greedily (argmax on the GPU). temp/topK/topP/repPen are read
// and ignored, the same as the GEN frame today.
//
// Header-only and free of OpenCL so the host test (test_raw_serve.cpp) runs it with a fake model.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace raw {

enum class End { EOS, STOP, MAX, USER, CTX, BAD };

inline const char* end_name(End e) {
    switch (e) {
        case End::EOS: return "eos";
        case End::STOP: return "stop";
        case End::MAX: return "max";
        case End::USER: return "user";
        case End::CTX: return "ctx";
        case End::BAD: return "bad";
    }
    return "bad";
}

struct Request {
    int max_tok = 0;
    float temp = 0.f, top_p = 1.f, rep = 1.f;
    int top_k = 0;
    std::vector<std::string> stops;
    std::string prompt;
};

// Reads one request. Leading Stop bytes and whitespace (a Stop that arrived after the last reply
// already ended) are skipped. Returns false on EOF or a malformed frame: the caller exits.
inline bool read_request(FILE* in, Request& r) {
    int c;
    while ((c = fgetc(in)) == 0x18 || c == '\n' || c == ' ' || c == '\r') {}
    if (c == EOF) return false;
    ungetc(c, in);
    char verb[16];
    int n_stops = 0, pr_n = 0;
    if (fscanf(in, "%15s %d %f %d %f %f %d %d", verb, &r.max_tok, &r.temp, &r.top_k, &r.top_p,
               &r.rep, &n_stops, &pr_n) != 8) return false;
    if (strcmp(verb, "RAW") != 0) return false;
    if (n_stops < 0 || n_stops > 64 || pr_n < 0 || pr_n > (64 << 20)) return false;
    if (fgetc(in) != '\n') return false;
    r.stops.clear();
    for (int i = 0; i < n_stops; ++i) {
        int len = -1;
        if (fscanf(in, "%d", &len) != 1 || len < 0 || len > 4096) return false;
        if (fgetc(in) != '\n') return false;
        std::string s(len, '\0');
        if (len && fread(&s[0], 1, len, in) != (size_t)len) return false;
        if (!s.empty()) r.stops.push_back(s);
    }
    r.prompt.assign(pr_n, '\0');
    if (pr_n && fread(&r.prompt[0], 1, pr_n, in) != (size_t)pr_n) return false;
    return true;
}

// Holds back the tail of the output that could still become a stop string, so a stop string is
// never printed, even when it arrives split over several tokens. Byte-level.
class StopMatcher {
  public:
    explicit StopMatcher(const std::vector<std::string>& stops) : stops_(stops) {}

    // Adds a piece. Returns the bytes that are safe to print now. `hit` turns true when a stop
    // string completed: the returned bytes are everything before it, and the reply must end.
    std::string push(const std::string& piece, bool& hit) {
        hit = false;
        held_ += piece;
        size_t first = std::string::npos;
        for (const auto& s : stops_) {
            size_t at = held_.find(s);
            if (at < first) first = at;
        }
        if (first != std::string::npos) {
            hit = true;
            std::string out = held_.substr(0, first);
            held_.clear();
            return out;
        }
        // Longest suffix of held_ that is a proper prefix of some stop string.
        size_t keep = 0;
        for (const auto& s : stops_) {
            const size_t lim = std::min(held_.size(), s.size() - 1);
            for (size_t k = lim; k > keep; --k)
                if (held_.compare(held_.size() - k, k, s, 0, k) == 0) { keep = k; break; }
        }
        std::string out = held_.substr(0, held_.size() - keep);
        held_.erase(0, held_.size() - keep);
        return out;
    }

    // Whatever is still held back (the reply ended for another reason).
    std::string flush() {
        std::string out;
        out.swap(held_);
        return out;
    }

  private:
    std::vector<std::string> stops_;
    std::string held_;
};

struct Result {
    End end = End::BAD;
    size_t prompt_tokens = 0, reused = 0;
    int produced = 0;
    double prefill_s = 0, decode_s = 0;
};

// Model concept (DeviceModel adapter in main.cpp, a fake in the host test):
//   void prompt_begin();                                // before reading the prompt
//   int  read_prompt(const int* ids, int n, int pos);  // feeds up to n tokens, returns how many
//   void prompt_end();                                  // drain the GPU after the prompt
//   void forward(int token, int pos);                   // one decode step
//   int  read_token();                                  // argmax of the last forward
//   void pace(double ms);                               // GPU yield between decode steps
// Tok concept: std::vector<int> encode(const std::string&) const;
//              std::string decode(const std::vector<int>&) const;
template <class Model, class Tok>
Result run(Model& model, const Tok& tok, int eos, int ctx_cap, const Request& rq,
           std::vector<int>& cached, const std::function<bool()>& stop_requested, FILE* out) {
    using clk = std::chrono::steady_clock;
    Result res;
    const std::vector<int> ids = tok.encode(rq.prompt);
    res.prompt_tokens = ids.size();
    if (ids.empty()) { res.end = End::BAD; return res; }
    if ((int)ids.size() >= ctx_cap) { res.end = End::CTX; return res; }   // cache left as it was

    const auto t0 = clk::now();
    size_t keep = 0;
    const size_t lim = std::min(cached.size(), ids.size() - 1);   // always feed the last token
    while (keep < lim && cached[keep] == ids[keep]) ++keep;
    cached.resize(keep);
    res.reused = keep;
    const int feed = (int)(ids.size() - 1 - keep);
    fprintf(stderr, "[kv] raw prompt %zu tokens: reused %zu, reading %d\n", ids.size(), keep, feed + 1);
    fflush(stderr);

    int pos = (int)keep, cur = ids.back();
    bool stopped = false;
    auto last = t0;
    model.prompt_begin();
    for (size_t i = keep; i + 1 < ids.size();) {
        if (stop_requested()) { stopped = true; break; }
        const int took = model.read_prompt(&ids[i], (int)(ids.size() - 1 - i), pos);
        if (took <= 0) break;
        cached.insert(cached.end(), ids.begin() + i, ids.begin() + i + took);
        pos += took;
        i += took;
        const auto now = clk::now();
        if (now - last > std::chrono::seconds(5)) {
            fprintf(stderr, "[prefill] %d/%d\n", (int)(i - keep), feed);
            fflush(stderr);
            last = now;
        }
    }
    model.prompt_end();
    const auto t1 = clk::now();
    res.prefill_s = std::chrono::duration<double>(t1 - t0).count();

    StopMatcher sm(rq.stops);
    res.end = stopped ? End::USER : End::MAX;
    const int max_tok = rq.max_tok > 0 ? rq.max_tok : ctx_cap;
    if (!stopped) {
        for (int i = 0;; ++i) {
            if (i >= max_tok) { res.end = End::MAX; break; }
            if (pos >= ctx_cap) { res.end = End::CTX; break; }
            if (stop_requested()) { res.end = End::USER; break; }
            const auto tt = clk::now();
            model.forward(cur, pos++);
            cached.push_back(cur);
            cur = model.read_token();
            model.pace(std::chrono::duration<double, std::milli>(clk::now() - tt).count());
            if (cur == eos) { res.end = End::EOS; break; }
            ++res.produced;
            bool hit = false;
            const std::string piece = sm.push(tok.decode({cur}), hit);
            if (!piece.empty()) { fwrite(piece.data(), 1, piece.size(), out); fflush(out); }
            if (hit) { res.end = End::STOP; break; }
        }
    }
    if (res.end != End::STOP) {
        const std::string rest = sm.flush();
        if (!rest.empty()) fwrite(rest.data(), 1, rest.size(), out);
    }
    res.decode_s = std::chrono::duration<double>(clk::now() - t1).count();
    if (res.end == End::USER) {
        fprintf(stderr, "[stop] raw reply ended after %d tokens\n", res.produced);
        fflush(stderr);
    }
    return res;
}

// Ends a reply on stdout: the 0x1E sentinel, then the RAW_END line.
inline void write_end(FILE* out, const Result& r) {
    fputc(0x1E, out);
    fprintf(out, "RAW_END %s prompt=%zu reused=%zu gen=%d prefill_ms=%.0f decode_ms=%.0f\n",
            end_name(r.end), r.prompt_tokens, r.reused, r.produced, r.prefill_s * 1000.0,
            r.decode_s * 1000.0);
    fflush(out);
}

}  // namespace raw
