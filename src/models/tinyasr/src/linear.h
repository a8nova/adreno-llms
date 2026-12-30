// The matrix product (kernels/linear.cl) and the choice of its shape on this GPU.
#pragma once
#include "engine.h"

enum { ACT_NONE = 0, ACT_SWOOSHL = 1, ACT_SWOOSHR = 2, ACT_TANH_SUM = 3 };

struct Shape { int r, lx, ly; };           // rows per work-item, work-group size (0: the driver picks)
static Kernel g_lin[4];                    // by log2 of the rows per work-item: 1, 2, 4, 8
static Shape g_enc = {4, 0, 0}, g_beam = {4, 0, 0};
static std::string g_lin_src;

static int log2i(int r) { return r == 8 ? 3 : r == 4 ? 2 : r == 2 ? 1 : 0; }
static const Kernel& lin_kernel(int r) {
    Kernel& k = g_lin[log2i(r)];
    if (!k.k) k = kern(build(g_lin_src, "-DR=" + std::to_string(r)), "linear");
    return k;
}

struct Lin { cl_mem w = nullptr, b = nullptr; int N = 0, K = 0; };
static Lin lin(const Weights& w, const std::string& p) {
    const Weights::T &a = w.at(p + ".weight"), &b = w.at(p + ".bias");
    Lin l;
    l.w = a.m;
    l.b = b.m;
    l.N = (int)(b.bytes / 4);
    l.K = (int)(a.bytes / 2 / l.N);
    return l;
}

// Y[m, :] = act(X[m, :] W^T + b) + res[m, :]
static void linear(Shape s, cl_mem X, int ldx, const Lin& L, cl_mem Y, int ldy, int M, int act = ACT_NONE,
                   cl_mem res = nullptr, int ldr = 0, int res_off = 0) {
    while (s.r > 1 && s.r / 2 >= M) s.r /= 2;   // fewer rows than the shape makes: no work on rows that are not there
    const bool in_place = res == Y;   // Y += product
    Kernel k = lin_kernel(s.r);
    static std::map<int, std::string> names;    // time per work-item depends on K: the pacer keeps a rate for each
    std::string& nm = names[L.K * 16 + s.r];
    if (nm.empty()) nm = "linear K=" + std::to_string(L.K);
    k.name = nm.c_str();
    Args(k)(X)(ldx)(L.w)(L.b ? L.b : L.w)(L.b ? 1 : 0)(Y)(ldy)(res && !in_place ? res : X)(res_off)(ldr)(in_place ? 2 : res ? 1 : 0)(M)(L.N)(L.K)(act);
    size_t g[2] = {(size_t)L.N / 4, (size_t)(M + s.r - 1) / s.r};
    const size_t l[2] = {(size_t)s.lx, (size_t)s.ly};
    const bool own = s.lx && l[0] * l[1] <= k.max_wg;
    if (own) for (int d = 0; d < 2; d++) g[d] = (g[d] + l[d] - 1) / l[d] * l[d];
    launch(k, 2, g, own ? l : nullptr);
}

// Which shape is fastest differs a lot between GPUs, so the first start times a few on real weights and keeps the
// choice in the kernel cache directory. Every shape makes the same sums; a shape whose result is off from the same
// product on the CPU (a compiler bug on that GPU) is never used, and if none is right the engine refuses to run.
static bool shape_ok(const Lin& L, cl_mem Y, int M, const std::vector<float>& x, const std::vector<__fp16>& w, const std::vector<float>& b) {
    std::vector<float> y((size_t)M * L.N);
    CK(clEnqueueReadBuffer(q, Y, CL_TRUE, 0, y.size() * 4, y.data(), 0, nullptr, nullptr));
    for (int m = 0; m < M; m += M > 1 ? M - 1 : 1)
        for (int n = 0; n < L.N; n += 37) {
            double s = b[n], mag = fabs(b[n]);
            for (int k = 0; k < L.K; k++) {
                const double t = (double)x[(size_t)m * L.K + k] * w[((size_t)(k / 4) * L.N + n) * 4 + k % 4];
                s += t;
                mag += fabs(t);
            }
            if (!(fabs(y[(size_t)m * L.N + n] - s) <= 1e-5 * mag + 1e-6)) return false;
        }
    return true;
}

static void tune(const Lin& enc, const Lin& beam) {
    const std::string sig = dev_str(CL_DEVICE_NAME) + "|" + dev_str(CL_DRIVER_VERSION) + "|" + std::to_string(fnv(g_lin_src));
    const std::string path = g_cache_dir + "/tune.txt";
    const char* env = getenv("TINYASR_TUNE");   // 1: time again
    if (!g_cache_dir.empty() && !(env && atoi(env))) {
        if (FILE* f = fopen(path.c_str(), "r")) {
            char line[1024] = {};
            const bool have = fgets(line, sizeof line, f) && std::string(line) == sig + "\n" &&
                              fscanf(f, "%d %d %d %d %d %d", &g_enc.r, &g_enc.lx, &g_enc.ly, &g_beam.r, &g_beam.lx, &g_beam.ly) == 6;
            fclose(f);
            if (have) return;
        }
    }
    const double t0 = now_ms();
    auto pick = [&](const char* what, const Lin& L, int M, const std::vector<Shape>& cand) {
        std::vector<float> x((size_t)M * L.K), b(L.N);
        uint32_t seed = 1;
        for (float& v : x) { seed = seed * 1664525u + 1013904223u; v = (float)(int32_t)seed / 2147483648.0f; }
        std::vector<__fp16> w((size_t)L.N * L.K);
        CK(clEnqueueReadBuffer(q, L.w, CL_TRUE, 0, w.size() * 2, w.data(), 0, nullptr, nullptr));
        CK(clEnqueueReadBuffer(q, L.b, CL_TRUE, 0, b.size() * 4, b.data(), 0, nullptr, nullptr));
        cl_mem X = buf(x.size() * 4, x.data()), Y = buf((size_t)M * L.N * 4);
        std::vector<double> ms(cand.size(), 1e9);
        std::vector<bool> ok(cand.size(), false);
        const std::vector<float> zero((size_t)M * L.N, 0.0f);
        for (size_t c = 0; c < cand.size(); c++) {
            if ((size_t)cand[c].lx * cand[c].ly > std::min(g_max_wg, lin_kernel(cand[c].r).max_wg)) continue;
            CK(clEnqueueWriteBuffer(q, Y, CL_TRUE, 0, zero.size() * 4, zero.data(), 0, nullptr, nullptr));
            linear(cand[c], X, L.K, L, Y, L.N, M);
            ok[c] = shape_ok(L, Y, M, x, w, b);
            if (!ok[c]) fprintf(stderr, "[tune] %s rows=%d wg=%dx%d gives WRONG results on this GPU, not used\n", what, cand[c].r, cand[c].lx, cand[c].ly);
        }
        // The GPU raises its clock only under load, so round 0 only warms it up, and the candidates take turns.
        int n = 1;
        for (int round = 0; round < 4; round++)
            for (size_t c = 0; c < cand.size(); c++) {
                if (!ok[c]) continue;
                CK(clFinish(q));
                const double t = now_ms();
                for (int i = 0; i < n; i++) linear(cand[c], X, L.K, L, Y, L.N, M);
                CK(clFinish(q));
                const double d = now_ms() - t;
                if (round) ms[c] = std::min(ms[c], d / n);
                else if (d < 4) n = std::max(n, std::min(16, (int)(4 / d) + 1));
            }
        clReleaseMemObject(X);
        clReleaseMemObject(Y);
        const size_t best = std::min_element(ms.begin(), ms.end()) - ms.begin();
        if (!ok[best]) { fprintf(stderr, "error: this GPU gives wrong results for the matrix product\n"); exit(3); }
        for (size_t c = 0; c < cand.size(); c++)
            fprintf(stderr, "[tune] %s rows=%d wg=%dx%d %.2f ms%s\n", what, cand[c].r, cand[c].lx, cand[c].ly, ms[c], c == best ? "  <-" : "");
        return cand[best];
    };
    g_enc = pick("encoder", enc, 32, {{8, 0, 0}, {8, 16, 4}, {8, 64, 1}, {4, 0, 0}, {4, 16, 4}, {4, 32, 2}, {4, 64, 1}, {4, 16, 8}, {2, 0, 0}, {2, 16, 4}, {2, 64, 1}});
    g_beam = pick("beam", beam, 4, {{4, 0, 0}, {4, 64, 1}, {4, 128, 1}, {4, 32, 1}, {4, 16, 1}, {2, 0, 0}, {2, 64, 2}, {2, 32, 2}, {1, 0, 0}, {1, 64, 4}, {1, 16, 4}});
    fprintf(stderr, "[tune] took %.1f s\n", (now_ms() - t0) / 1e3);
    if (!g_cache_dir.empty()) {
        char s[96];
        snprintf(s, sizeof s, "\n%d %d %d %d %d %d\n", g_enc.r, g_enc.lx, g_enc.ly, g_beam.r, g_beam.lx, g_beam.ly);
        const std::string out = sig + s;
        write_cache(path, out.data(), out.size());
    }
}
