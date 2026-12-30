// The Edgi app's subprocess protocol, the same as src/models/bonsai/src/main.cpp:
//   argv: <prompt> <maxTokens> [--chat] [--serve] [--system <s>] [--history <f>] [--temperature f] [--top-k i]
//         [--top-p f] [--repetition-penalty f]
//   weights/ and kernels/ in the working directory; reply text on stdout; BENCHMARK and the device banner on stderr.
//   --serve: "GEN <maxTok> <temp> <topK> <topP> <repPen> <sysBytes> <prBytes> <useHist>\n" + system + prompt on
//   stdin per reply, 0x1E on stdout after each. Byte 0x18 on stdin stops the current reply.
// top-k and top-p are accepted but not used: sampling is over the tokens within MIN_P of the most likely one.
#pragma once
#include "engine.h"
#include "gpu_setup.h"
#include "tokenizer.h"

#include <poll.h>

static const int FIRST_SPECIAL = 124893;   // ids from here on are control tokens
static const int THINK_END = 124902;
static const float MIN_P = 0.05f;
static const int kStopByte = 0x18;
typedef std::vector<std::pair<char, std::string>> Turns;

static void print_banner() {
    const std::string ext = dev_str(CL_DEVICE_EXTENSIONS);
    auto num = [](cl_device_info w) { cl_ulong v = 0; p_clGetDeviceInfo(dev, w, sizeof v, &v, nullptr); return (unsigned long long)v; };
    auto has = [&](const char* e) { return ext.find(e) != std::string::npos ? "yes" : "no"; };
    fprintf(stderr, "── OpenCL device ──\ndevice  %s\nversion  %s\ndriver  %s\n", dev_str(CL_DEVICE_NAME).c_str(),
            dev_str(CL_DEVICE_VERSION).c_str(), dev_str(CL_DRIVER_VERSION).c_str());
    fprintf(stderr, "compute_units  %llu\nmax_clock_MHz  %llu\nmax_workgroup  %llu\nglobal_mem  %llu MB\nlocal_mem  %llu KB\n",
            num(CL_DEVICE_MAX_COMPUTE_UNITS), num(CL_DEVICE_MAX_CLOCK_FREQUENCY), num(CL_DEVICE_MAX_WORK_GROUP_SIZE),
            num(CL_DEVICE_GLOBAL_MEM_SIZE) >> 20, num(CL_DEVICE_LOCAL_MEM_SIZE) >> 10);
    fprintf(stderr, "cl_khr_fp16  %s\nqcom_perf_hint  %s\nqcom_recordable_queues  %s\nqcom_dot_product8  %s\nqcom_reqd_sub_group_size  %s\n",
            has("cl_khr_fp16"), has("cl_qcom_perf_hint"), has("cl_qcom_recordable_queues"), has("cl_qcom_dot_product8"),
            has("cl_qcom_reqd_sub_group_size"));
    fprintf(stderr, "cl_device_extensions  %s\n", ext.c_str());
    fflush(stderr);
}

static bool g_think = false;

// chat_template.jinja (LiquidAI/LFM3-1.7B) without tools: thinking off closes an empty block before every reply, and
// past replies carry only what came after their thinking.
static std::string chat_template(const std::string& system, const Turns& hist, const std::string& user) {
    std::string s = "<|startoftext|>";
    if (!system.empty()) s += "<|im_start|>system\n" + system + "<|im_end|>\n";
    for (auto& t : hist) {
        if (t.first == 'A') {
            std::string a = t.second;
            size_t e = a.rfind("</think>");
            if (e != std::string::npos) {
                a = a.substr(e + 8);
                size_t b = a.find_first_not_of(" \t\r\n"), z = a.find_last_not_of(" \t\r\n");
                a = b == std::string::npos ? "" : a.substr(b, z - b + 1);
            }
            s += "<|im_start|>assistant\n<think></think>" + a + "<|im_end|>\n";
        } else {
            s += "<|im_start|>user\n" + t.second + "<|im_end|>\n";
        }
    }
    return s + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>" + (g_think ? "" : "</think>");
}

static Turns read_history() {
    Turns h;
    FILE* f = fopen("history.bin", "rb");
    if (!f) return h;
    char role;
    long n;
    while (fscanf(f, " %c %ld", &role, &n) == 2 && n >= 0 && n < (1 << 24)) {
        fgetc(f);   // the newline after the size
        std::string txt(n, '\0');
        if (fread(&txt[0], 1, n, f) != (size_t)n) break;
        fgetc(f);
        h.push_back({role == 'A' ? 'A' : 'U', txt});
    }
    fclose(f);
    return h;
}

// Drops the oldest turns until prompt + reply fit the context; the reply keeps up to half of it. A single prompt
// longer than the rest keeps its end, the part the user just wrote.
static std::vector<int> fit_prompt(const Tokenizer& tk, const std::string& system, Turns hist, const std::string& user, int n_gen) {
    const int room = MAXPOS - std::min(n_gen, MAXPOS / 2);
    std::vector<int> ids = tk.encode(chat_template(system, hist, user));
    while ((int)ids.size() > room && !hist.empty()) {
        hist.erase(hist.begin());
        ids = tk.encode(chat_template(system, hist, user));
    }
    if ((int)ids.size() > room) ids.erase(ids.begin(), ids.end() - room);
    return ids;
}

static bool stop_requested() {
    pollfd p{0, POLLIN, 0};
    if (poll(&p, 1, 0) <= 0) return false;
    int c = getchar();
    if (c != kStopByte && c != EOF) ungetc(c, stdin);   // the next request also ends this reply
    return true;
}

struct Sampling { float temp = 0.1f, rep = 1.1f; };

// One conversation's state on the GPU: `cached` is the token at each position the model has read. Attention keys and
// values can be rewound to any position. The convolutions keep only the last 32 positions, so a rewind further than
// that goes back to the copy taken at the end of the last prompt, or to the start.
struct Chat {
    Target& T;
    Tokenizer& tk;
    cl_mem seen, snap[NL] = {};
    std::vector<int> cached;
    int snap_len = 0;
    int ring_end = 0, snap_end = 0;   // one past the highest position ever written into the rings / their copy
    uint32_t seed;

    Chat(Target& t, Tokenizer& k) : T(t), tk(k) {
        seen = buf(VOCAB);
        for (int i = 0; i < NL; i++) if (T.ring[i]) snap[i] = buf(32 * D * 4);
        timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        seed = (uint32_t)(ts.tv_nsec ^ ts.tv_sec * 2654435761u);
        if (const char* s = getenv("LFM3_SEED")) seed = (uint32_t)atoi(s);
    }

    void copy_rings(bool save) {
        for (int i = 0; i < NL; i++)
            if (T.ring[i])
                CK(p_clEnqueueCopyBuffer(q, save ? T.ring[i] : snap[i], save ? snap[i] : T.ring[i], 0, 0, 32 * D * 4, 0, nullptr, nullptr));
    }

    // How much of `ids` is already read, with the convolution state put where that point needs it.
    int rewind(const std::vector<int>& ids) {
        int keep = 0, lim = (int)std::min(cached.size(), ids.size() - 1);   // the last token is always read again
        while (keep < lim && cached[keep] == ids[keep]) keep++;
        const int reach = 32 - 6;   // ring slots minus the 6 past inputs a convolution needs
        // A slot is lost once a position 32 further on was written, also by text that has been abandoned since:
        // `ring_end` counts, not cached.size().
        if (ring_end - keep > reach) {
            const int back = std::min(keep, snap_len);
            if (back > 0 && snap_end - back <= reach) {
                copy_rings(false);
                keep = back;
                ring_end = snap_end;
            } else {
                keep = ring_end = 0;
            }
        }
        // The copy also holds the inputs after `keep`, which are no longer this conversation's: if this prompt is
        // stopped before it takes a new copy, the next one must not go back to it.
        if (keep < snap_len) snap_len = 0;
        cached.resize(keep);
        return keep;
    }

    void reply(const std::vector<int>& ids, int n_gen, Sampling s, bool can_stop) {
        const double t0 = now_ms();
        const int P = (int)ids.size(), keep = rewind(ids);
        fprintf(stderr, "[kv] prompt %d tokens: reused %d, reading %d\n", P, keep, P - keep);
        fflush(stderr);
        std::vector<uint8_t> flags(VOCAB, 0);
        for (int i : ids) if (i < FIRST_SPECIAL) flags[i] = 1;
        // Of the control tokens a reply may only hold the end of turn and the end of thinking. The second one also with
        // thinking off: the model sometimes thinks anyway (its README says so), and without a way to end that it
        // rambles to the token limit. The app moves the text before a lone </think> to the reasoning part.
        for (int i = FIRST_SPECIAL; i < VOCAB; i++) flags[i] = i == EOS || i == THINK_END ? 0 : 2;
        CK(p_clEnqueueWriteBuffer(q, seen, CL_TRUE, 0, VOCAB, flags.data(), 0, nullptr, nullptr));

        bool stopped = false;
        double last = t0;
        g_pacer.begin();
        for (int p0 = keep; p0 < P;) {
            if (can_stop && stop_requested()) { stopped = true; break; }
            const int M = std::min(MAXM, P - p0);
            CK(p_clEnqueueWriteBuffer(q, T.tok, CL_TRUE, 0, M * 4, &ids[p0], 0, nullptr, nullptr));
            T.forward(T.tok, M, p0, p0 + M == P ? M - 1 : M);
            ring_end = std::max(ring_end, p0 + M);
            cached.insert(cached.end(), ids.begin() + p0, ids.begin() + p0 + M);
            p0 += M;
            if (now_ms() - last > 5000) {   // the app takes 180 s without output for a hang
                fprintf(stderr, "[prefill] %d/%d\n", p0 - keep, P - keep);
                fflush(stderr);
                last = now_ms();
            }
        }
        if (stopped) {
            CK(p_clFinish(q));
            fprintf(stderr, "[stop] reply ended after 0 tokens\n");
            bench(0, 0, 0, 0);
            return;
        }
        copy_rings(true);
        snap_len = P;
        snap_end = ring_end;

        int id[2], n = 0;
        cl_event ev[2] = {};
        auto pick = [&](int i) {
            cl_kernel k = k_sample;
            const int V = VOCAB, fs = FIRST_SPECIAL;
            const float cut = -s.temp * logf(MIN_P);
            const uint32_t sd = seed = seed * 1664525u + 1013904223u;
            arg(k, 0, T.logits); arg(k, 1, V); arg(k, 2, seen); arg(k, 3, s.rep); arg(k, 4, s.temp); arg(k, 5, cut);
            arg(k, 6, sd); arg(k, 7, fs); arg(k, 8, T.tok);
            size_t g = 256;
            launch(k, 1, &g, &g, "sample", 1, V, 0);
            CK(p_clEnqueueReadBuffer(q, T.tok, CL_FALSE, 0, 4, &id[i & 1], 0, nullptr, &ev[i & 1]));
            CK(p_clFlush(q));
        };
        n_gen = std::min(n_gen, MAXPOS - P);
        pick(0);
        double t1 = 0;
        // The next token's pass is queued before this one is read back. After the last one that pass is wasted, and
        // its inputs sit past the end of `cached`, where the next prompt overwrites them.
        int ahead = 0;
        for (;; n++) {
            const bool more = n + 1 < n_gen;
            if (more) { T.forward(T.tok, 1, P + n, 0); ring_end = std::max(ring_end, P + n + 1); ahead = 1; pick(n + 1); } else ahead = 0;
            CK(p_clWaitForEvents(1, &ev[n & 1]));
            p_clReleaseEvent(ev[n & 1]);
            if (!n) t1 = now_ms();
            const int cur = id[n & 1];
            if (ahead) cached.push_back(cur);   // it has been read (queued) at position P + n
            if (cur == EOS) break;
            const std::string piece = tk.token_bytes(cur);   // raw: an emoji can be several tokens, the app joins the bytes
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
            if (!more) { n++; break; }
            if (can_stop && stop_requested()) { stopped = true; n++; break; }
        }
        CK(p_clFinish(q));
        if (ahead) p_clReleaseEvent(ev[(stopped ? n : n + 1) & 1]);
        const double t2 = now_ms();
        if (stopped) fprintf(stderr, "[stop] reply ended after %d tokens\n", n);
        bench(t1 - t0, P - keep, t2 - t1, n);
    }

    static void bench(double read_ms, int n_prompt, double write_ms, int n) {
        fprintf(stderr, "\nBENCHMARK prefill_tokens_per_sec: %.3f\n", read_ms > 0 ? n_prompt / read_ms * 1e3 : 0.0);
        fprintf(stderr, "BENCHMARK decode_tokens_per_sec: %.3f\n", write_ms > 0 ? n / write_ms * 1e3 : 0.0);
        fprintf(stderr, "BENCHMARK time_to_first_token_sec: %.3f\n", read_ms / 1e3);
        fprintf(stderr, "BENCHMARK n_generated_tokens: %d\n", n);
        FILE* f = fopen("/proc/self/status", "r");
        char ln[256];
        while (f && fgets(ln, sizeof ln, f))
            if (!strncmp(ln, "VmHWM:", 6)) fprintf(stderr, "BENCHMARK peak_cpu_memory_mb: %.1f\n", atol(ln + 6) / 1024.0);
        if (f) fclose(f);
        fflush(stderr);
    }
};

static int app_main(int argc, char** argv) {
    const std::string prompt = argv[1];
    int n_gen = atoi(argv[2]);
    if (n_gen <= 0) n_gen = 256;
    bool chat = false, serve = false;
    std::string system;
    Sampling s;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        const bool v = i + 1 < argc;
        if (a == "--chat") chat = true;
        else if (a == "--serve") serve = true;
        else if (a == "--system" && v) system = argv[++i];
        else if (a == "--temperature" && v) s.temp = (float)atof(argv[++i]);
        else if (a == "--repetition-penalty" && v) s.rep = (float)atof(argv[++i]);
        else if ((a == "--top-k" || a == "--top-p" || a == "--history") && v) ++i;
    }
    const char* th = getenv("BONSAI_THINK");   // the app's name for "show the reasoning", for every model
    g_think = th && atoi(th);
    g_cache_dir = "kernel_cache";
    mkdir(g_cache_dir.c_str(), 0755);
    Tokenizer tk;
    if (!tk.load("weights/tokenizer.txt")) DIE("cannot load weights/tokenizer.txt");
    Target T;
    gpu_setup("kernels");
    print_banner();
    size_t total = 0;
    if (g_rows) T.w.reorder = reorder;
    load_blob("weights", "model.q4", T.w, total);
    T.alloc();
    tune(T.w);
    CK(p_clFinish(q));
    Chat c(T, tk);
    if (!serve) {
        c.reply(chat ? fit_prompt(tk, system, read_history(), prompt, n_gen) : tk.encode(prompt), n_gen, s, false);
        return 0;
    }
    setvbuf(stdin, nullptr, _IONBF, 0);   // poll() must see every byte: see bonsai's main.cpp
    fprintf(stderr, "SERVE_READY stop\n");
    fflush(stderr);
    for (;;) {
        int ch;
        while ((ch = getchar()) == kStopByte || ch == '\n' || ch == ' ') {}
        if (ch == EOF) return 0;
        ungetc(ch, stdin);
        char verb[16];
        int max_tok, topk_, sys_n, pr_n, use_hist;
        float topp_;
        if (scanf("%15s %d %f %d %f %f %d %d %d", verb, &max_tok, &s.temp, &topk_, &topp_, &s.rep, &sys_n, &pr_n, &use_hist) != 9 ||
            strcmp(verb, "GEN") != 0 || sys_n < 0 || pr_n < 0)
            return 0;
        getchar();
        std::string sys(sys_n, '\0'), pr(pr_n, '\0');
        if (sys_n && fread(&sys[0], 1, sys_n, stdin) != (size_t)sys_n) return 0;
        if (pr_n && fread(&pr[0], 1, pr_n, stdin) != (size_t)pr_n) return 0;
        const int gen = max_tok > 0 ? max_tok : n_gen;
        c.reply(fit_prompt(tk, sys, use_hist ? read_history() : Turns{}, pr, gen), gen, s, true);
        fputc(0x1E, stdout);
        fflush(stdout);
    }
}
