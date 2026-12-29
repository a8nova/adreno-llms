// LFM3-1.7B Q4_0, OpenCL. Command-line modes (the app modes live in app_mode.h):
//   lfm3_1_7b_inference --model-dir DIR --kernels DIR --prompt "..." [--max-new-tokens N] [--think]
//   ... --score-tokens FILE.json --out FILE.json     top-10 tokens and logits after every position (reference check)
//   ... --sweep                                      time every matrix-product shape, checked against the CPU
#include "app_mode.h"
#include "engine.h"
#include "tokenizer.h"
#include "gpu_setup.h"

static std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}

static std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> v;
    for (const char *c = s.c_str(), *e = c + s.size(); c < e;) {
        if (isdigit((unsigned char)*c)) { char* n; v.push_back((int)strtol(c, &n, 10)); c = n; }
        else c++;
    }
    return v;
}

// Times mm_q4 / mm_i8 over real weights for a list of shapes; error is against a double-precision CPU product.
static void sweep(Target& T) {
    struct Case { const char* n; bool i8; int K, N; };
    const Case cs[] = {{"L0.w13", false, D, 2 * FF}, {"L0.w2", false, FF, D}, {"L2.qkvg", false, D, QKVG}, {"embed", true, D, VOCAB}};
    std::vector<float> x((size_t)8 * FF);
    unsigned r = 12345;
    for (auto& v : x) { r = r * 1103515245u + 12345u; v = ((r >> 16) % 2001 - 1000) / 500.f; }
    cl_mem X = buf(x.size() * 4, x.data());
    for (const Case& c : cs) {
        cl_mem W = T.w.get(c.n), Sc = T.w.get(std::string(c.n) + ".s");
        const int KB = c.K / 32, RN = 64, bw = c.i8 ? 32 : 16, sc = c.i8 ? 2 : 1;
        const size_t rows = g_rows ? c.N : RN;   // [KB][N]: the first rows are spread over the whole tensor
        std::vector<uint8_t> w(rows * KB * bw);
        std::vector<__fp16> s(rows * KB * sc);
        CK(p_clEnqueueReadBuffer(q, W, CL_TRUE, 0, w.size(), w.data(), 0, nullptr, nullptr));
        CK(p_clEnqueueReadBuffer(q, Sc, CL_TRUE, 0, s.size() * 2, s.data(), 0, nullptr, nullptr));
        std::vector<double> ref(RN);
        double rms = 0;
        for (int n = 0; n < RN; n++) {
            double a = 0;
            for (int b = 0; b < KB; b++)
                for (int j = 0; j < 32; j++) {
                    size_t o = g_rows ? (size_t)b * c.N + n : (size_t)n * KB + b;
                    double wv = c.i8 ? (int8_t)w[o * 32 + j] * (double)s[o * 2 + j / 16]
                                     : (((w[o * 16 + j % 16] >> (j < 16 ? 0 : 4)) & 15) - 8) * (double)s[o];
                    a += wv * x[b * 32 + j];
                }
            ref[n] = a;
            rms += a * a / RN;
        }
        for (int v = 0; v < NMT; v++) {
            const int M = MTS[v];
            if (c.i8 && M > 1 && !g_rows) continue;
            double best = 1e9;
            char bs[64] = "";
            for (Shape sh : {Shape{1, 1, 64}, Shape{1, 2, 64}, Shape{1, 4, 64}, Shape{2, 1, 64}, Shape{2, 2, 64}, Shape{2, 4, 64}, Shape{4, 1, 64},
                             Shape{4, 2, 64}, Shape{4, 4, 64}, Shape{8, 2, 64}, Shape{8, 4, 64}, Shape{16, 4, 64}, Shape{64, 4, 64},
                             Shape{1, 2, 32}, Shape{2, 2, 32}, Shape{4, 4, 128}, Shape{16, 4, 128}}) {
                if (sh.rpl * M > 32 || sh.lpr > KB || (g_rows && (sh.lpr != 1 || sh.rpl != 1))) continue;
                cl_kernel k = build_mm(c.i8, sh, M);
                size_t kw = 0;
                p_clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof kw, &kw, nullptr);
                if (kw < (size_t)sh.wg) { p_clReleaseKernel(k); continue; }
                quant_x(X, c.K, M, FF);
                auto run = [&] { mm_run(k, sh, W, Sc, T.logits, c.K, c.N, M, c.N, 0, "sweep"); };
                run();
                CK(p_clFinish(q));
                std::vector<float> y(RN);
                CK(p_clEnqueueReadBuffer(q, T.logits, CL_TRUE, 0, RN * 4, y.data(), 0, nullptr, nullptr));
                double e = 0;
                for (int n = 0; n < RN; n++) e += (y[n] - ref[n]) * (y[n] - ref[n]) / RN;
                int it = 6;
                double ms = 1e9;
                for (int rep = 0; rep < 2; rep++) {
                    double t = now_ms();
                    for (int i = 0; i < it; i++) run();
                    CK(p_clFinish(q));
                    ms = std::min(ms, (now_ms() - t) / it);
                }
                bool ok = std::sqrt(e / rms) < 0.02;
                printf("SWEEP %s M=%d lpr=%d rpl=%d wg=%d  %.3f ms  %.3f ms/row  %.1f GB/s  err %.4f%s\n", c.n, M, sh.lpr, sh.rpl, sh.wg, ms,
                       ms / M, (double)c.N * KB * (bw + 2 * sc) / 1e6 / ms, std::sqrt(e / rms), ok ? "" : "  WRONG");
                fflush(stdout);
                if (ok && ms < best) { best = ms; snprintf(bs, sizeof bs, "lpr=%d rpl=%d wg=%d", sh.lpr, sh.rpl, sh.wg); }
                p_clReleaseKernel(k);
            }
            printf("BEST %s M=%d %s %.3f ms (%.3f ms/row)\n", c.n, M, bs, best, best / M);
            fflush(stdout);
        }
    }
}

int main(int argc, char** argv) {
    // The app calls it as <prompt> <maxTokens> ...; the development modes below start with a flag.
    if (argc >= 3 && strncmp(argv[1], "--", 2) != 0) return app_main(argc, argv);
    std::string prompt, score_file, out_path, dir = ".", kernels = "kernels";
    int max_new = 96;
    bool think = false, do_sweep = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) DIE("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--prompt") prompt = next();
        else if (a == "--score-tokens") score_file = next();
        else if (a == "--max-new-tokens") max_new = atoi(next().c_str());
        else if (a == "--out") out_path = next();
        else if (a == "--model-dir") dir = next();
        else if (a == "--kernels") kernels = next();
        else if (a == "--cache-dir") g_cache_dir = next();
        else if (a == "--think") think = true;
        else if (a == "--sweep") do_sweep = true;
        else DIE("unknown flag %s", a.c_str());
    }
    const char* pf = getenv("NNOPT_PROFILE");
    g_prof = pf && *pf;
    double t0 = now_ms();
    Target T;
    gpu_setup(kernels);
    double tk0 = now_ms();
    size_t total = 0;
    if (g_rows) T.w.reorder = reorder;
    load_blob(dir, "model.q4", T.w, total);
    T.alloc();
    tune(T.w);
    CK(p_clFinish(q));
    fprintf(stderr, "[load] kernels %.0f ms, weights %.0f ms, %.2f GB\n", tk0 - t0, now_ms() - tk0, total / 1e9);
    if (do_sweep) { sweep(T); return 0; }

    if (!score_file.empty()) {
        std::vector<int> toks = parse_ints(read_file(score_file));
        const int L = (int)toks.size(), K = 10;
        std::vector<int> ids((size_t)L * K);
        std::vector<float> vals((size_t)L * K);
        double tg = now_ms();
        for (int p0 = 0; p0 < L; p0 += MAXM) {
            int M = std::min(MAXM, L - p0);
            CK(p_clEnqueueWriteBuffer(q, T.tok, CL_TRUE, 0, M * 4, &toks[p0], 0, nullptr, nullptr));
            T.forward(T.tok, M, p0, 0);
            topk(T.logits, M, VOCAB, VOCAB, K, T.ids, T.vals, K);
            CK(p_clEnqueueReadBuffer(q, T.ids, CL_TRUE, 0, M * K * 4, &ids[(size_t)p0 * K], 0, nullptr, nullptr));
            CK(p_clEnqueueReadBuffer(q, T.vals, CL_TRUE, 0, M * K * 4, &vals[(size_t)p0 * K], 0, nullptr, nullptr));
        }
        fprintf(stderr, "[score] %d tokens, %.0f ms\n", L, now_ms() - tg);
        FILE* f = out_path.empty() ? stdout : fopen(out_path.c_str(), "w");
        for (int i = 0; i < L; i++) {
            fprintf(f, "SCORE %d", i);
            for (int k = 0; k < K; k++) fprintf(f, " %d:%.4f", ids[(size_t)i * K + k], vals[(size_t)i * K + k]);
            fprintf(f, "\n");
        }
        if (f != stdout) fclose(f);
        return 0;
    }

    Tokenizer tk;
    if (!tk.load((dir + "/tokenizer.txt").c_str())) DIE("cannot load tokenizer.txt");
    std::vector<int> p = tk.encode("<|startoftext|><|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>" + (think ? "" : "</think>"));
    const int P = (int)p.size();
    if (P + max_new > MAXPOS) DIE("prompt %d + %d new tokens exceeds the %d-token cache", P, max_new, MAXPOS);
    double t1 = now_ms();
    for (int p0 = 0; p0 < P; p0 += MAXM) {
        int M = std::min(MAXM, P - p0);
        CK(p_clEnqueueWriteBuffer(q, T.tok, CL_TRUE, 0, M * 4, &p[p0], 0, nullptr, nullptr));
        T.forward(T.tok, M, p0, p0 + M == P ? M - 1 : M);
    }
    std::vector<int> out;
    double t2 = 0;
    // The next step is queued before this step's token is read back: its id is already in T.tok on the GPU.
    const bool ahead = !(getenv("LFM3_AHEAD") && atoi(getenv("LFM3_AHEAD")) == 0);
    int id[2];
    cl_event ev[2] = {};
    auto pick = [&](int i) {
        topk(T.logits, 1, VOCAB, VOCAB, 1, T.tok, T.vals, 1);
        CK(p_clEnqueueReadBuffer(q, T.tok, CL_FALSE, 0, 4, &id[i & 1], 0, nullptr, &ev[i & 1]));
        CK(p_clFlush(q));
    };
    pick(0);
    for (int n = 0;; n++) {
        const bool more = n + 1 < max_new;
        if (ahead && more) { T.forward(T.tok, 1, P + n, 0); pick(n + 1); }
        CK(p_clWaitForEvents(1, &ev[n & 1]));
        p_clReleaseEvent(ev[n & 1]);
        if (g_prof) { prof_collect(); g_phase = "decode"; }
        if (!n) t2 = now_ms();
        out.push_back(id[n & 1]);
        if (out.back() == EOS || !more) break;
        if (!ahead) { T.forward(T.tok, 1, P + n, 0); pick(n + 1); }
    }
    CK(p_clFinish(q));
    double t3 = now_ms();
    printf("prompt_ids:"); for (int i : p) printf(" %d", i);
    printf("\noutput_ids:"); for (int i : out) printf(" %d", i);
    printf("\ntext: %s\n", json_str(tk.decode(out)).c_str());
    fprintf(stderr, "BENCHMARK prefill_tokens_per_sec: %.3f\nBENCHMARK decode_tokens_per_sec: %.3f\nBENCHMARK time_to_first_token_sec: %.3f\n",
            P / (t2 - t1) * 1e3, (out.size() - 1) / (t3 - t2) * 1e3, (t2 - t1) / 1e3);
    if (g_prof)
        for (auto& kv : g_profrows) fprintf(stderr, "PROF %s ms=%.2f count=%d\n", kv.first.c_str(), kv.second.ms, kv.second.count);
    return 0;
}
