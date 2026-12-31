// The matrix product (kernels/linear.cl) and the choice of its shape on this GPU.
#pragma once
#include "engine.h"

enum { ACT_NONE = 0, ACT_SWOOSHL = 1, ACT_SWOOSHR = 2, ACT_TANH_SUM = 3, ACT_SILU = 4, ACT_SWASH = 5 };

struct Shape { int r, lx, ly, half = 0; };   // rows per work-item, work-group size (0: the driver picks), sums in fp16
static Kernel g_lin[4][4];                 // by the bits per weight (4, 8, 16; 3: 4 with sums in fp16) and log2 of the rows
static Shape g_enc = {4, 0, 0}, g_live = {4, 0, 0}, g_beam = {4, 0, 0};   // g_live: the encoder on the few rows of a live update
static std::string g_lin_src;

static int log2i(int r) { return r > 1 ? 1 + log2i(r / 2) : 0; }
static const Kernel& lin_kernel(int bits, int r, bool half) {
    half = half && bits == 4;
    Kernel& k = g_lin[half ? 3 : log2i(bits) - 2][log2i(r)];
    if (!k.k) k = kern(build(g_lin_src, "-DBITS=" + std::to_string(bits) + " -DR=" + std::to_string(r) + (half ? " -DHALF" : "")), "linear");
    return k;
}

struct Lin { cl_mem w = nullptr, s = nullptr, b = nullptr; int bits = 16, N = 0, K = 0; };   // s: the scales of 4 and 8 bits
static Lin lin_no_bias(const Weights& w, const std::string& name, int N) {
    const Weights::T& a = w.at(name);
    Lin l;
    l.w = a.m;
    l.bits = a.bits;
    if (a.bits < 16) l.s = w.get(name + ".scale");
    l.N = N;
    l.K = (int)(a.bytes * 8 / a.bits / N);
    return l;
}
static Lin lin(const Weights& w, const std::string& p) {
    const Weights::T& b = w.at(p + ".bias");
    Lin l = lin_no_bias(w, p + ".weight", (int)(b.bytes / 4));
    l.b = b.m;
    return l;
}

template <class T> static std::vector<T> read_back(cl_mem m, size_t n) {
    std::vector<T> v(n);
    CK(clEnqueueReadBuffer(q, m, CL_TRUE, 0, n * sizeof(T), v.data(), 0, nullptr, nullptr));
    return v;
}
// The matrix on the CPU as [N][K]
static std::vector<float> dense(const Lin& L) {
    const size_t N = L.N, K = L.K;
    std::vector<float> o(N * K);
    const std::vector<uint8_t> c = read_back<uint8_t>(L.w, N * K * L.bits / 8);
    std::vector<__fp16> s;
    if (L.s) s = read_back<__fp16>(L.s, (K + 63) / 64 * N);
    for (size_t n = 0; n < N; n++)
        for (size_t k = 0; k < K; k++) {
            float& v = o[n * K + k];
            if (L.bits == 16) v = ((const __fp16*)c.data())[(k / 4 * N + n) * 4 + k % 4];
            else if (L.bits == 8) v = (float)(int8_t)c[(k / 4 * N + n / 4 * 4) * 4 + k % 4 * 4 + n % 4];
            else v = (float)((int32_t)(((const uint32_t*)c.data())[k / 8 * N + n] << (28 - k % 8 * 4)) >> 28);
            if (L.s) v *= s[k / 64 * N + n];
        }
    return o;
}
// An fp16 matrix from [N][K]
static Lin lin_fp16(const std::vector<float>& a, int N, int K) {
    std::vector<__fp16> b(a.size());
    for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) b[((size_t)(k / 4) * N + n) * 4 + k % 4] = (__fp16)a[(size_t)n * K + k];
    Lin l;
    l.w = buf(b.size() * 2, b.data());
    l.N = N;
    l.K = K;
    return l;
}
// The rows `ids` of a matrix (-1: a row of zeros), still packed. ids.size() % 4 == 0
static Lin lin_rows(const Lin& L, const std::vector<int>& ids) {
    const size_t R = L.N, N = ids.size(), K = L.K;
    Lin l = L;
    l.N = (int)N;
    const std::vector<uint8_t> c = read_back<uint8_t>(L.w, R * K * L.bits / 8);
    std::vector<uint8_t> o(N * K * L.bits / 8, 0);
    for (size_t n = 0; n < N; n++) {
        if (ids[n] < 0) continue;
        const size_t r = ids[n];
        if (L.bits == 8) for (size_t k = 0; k < K; k++) o[(k / 4 * N + n / 4 * 4) * 4 + k % 4 * 4 + n % 4] = c[(k / 4 * R + r / 4 * 4) * 4 + k % 4 * 4 + r % 4];
        else if (L.bits == 16) for (size_t k = 0; k < K / 4; k++) memcpy(&o[(k * N + n) * 8], &c[(k * R + r) * 8], 8);
        else for (size_t k = 0; k < K / 8; k++) memcpy(&o[(k * N + n) * 4], &c[(k * R + r) * 4], 4);
    }
    l.w = buf(o.size(), o.data());
    if (L.s) {
        const size_t P = (K + 63) / 64;
        const std::vector<__fp16> s = read_back<__fp16>(L.s, P * R);
        std::vector<__fp16> so(P * N, 0);
        for (size_t j = 0; j < P; j++) for (size_t n = 0; n < N; n++) if (ids[n] >= 0) so[j * N + n] = s[j * R + ids[n]];
        l.s = buf(so.size() * 2, so.data());
    }
    return l;
}

// Y[m, :] = act(X[m, :] W^T + b) + res[m, :]
static void linear(Shape s, cl_mem X, int ldx, const Lin& L, cl_mem Y, int ldy, int M, int act = ACT_NONE,
                   cl_mem res = nullptr, int ldr = 0, int res_off = 0, int y_off = 0) {
    while (s.r > 1 && s.r / 2 >= M) s.r /= 2;   // fewer rows than the shape makes: no work on rows that are not there
    const bool in_place = res == Y;   // Y += product
    Kernel k = lin_kernel(L.bits, s.r, s.half);
    static std::map<int, std::string> names;    // time per work-item depends on K: the pacer keeps a rate for each
    std::string& nm = names[(L.K * 16 + s.r) * 32 + L.bits];
    if (nm.empty()) nm = "linear" + std::to_string(L.bits) + " K=" + std::to_string(L.K);
    k.name = nm.c_str();
    Args(k)(X)(ldx)(L.w)(L.s ? L.s : L.w)(L.b ? L.b : L.w)(L.b ? 1 : 0)(Y)(y_off)(ldy)(res && !in_place ? res : X)(res_off)(ldr)(in_place ? 2 : res ? 1 : 0)(M)(L.N)(L.K)(act);
    size_t g[2] = {(size_t)L.N / 4, (size_t)(M + s.r - 1) / s.r};
    const size_t l[2] = {(size_t)s.lx, (size_t)s.ly};
    const bool own = s.lx && l[0] * l[1] <= k.max_wg;
    if (own) for (int d = 0; d < 2; d++) g[d] = (g[d] + l[d] - 1) / l[d] * l[d];
    launch(k, 2, g, own ? l : nullptr);
}

static void enc_linear(cl_mem X, int ldx, const Lin& L, cl_mem Y, int ldy, int M, int act = ACT_NONE, cl_mem res = nullptr, int ldr = 0,
                       int res_off = 0, int y_off = 0) {
    linear(M <= 16 ? g_live : g_enc, X, ldx, L, Y, ldy, M, act, res, ldr, res_off, y_off);
}

// Which shape is fastest differs a lot between GPUs, so the first start times a few on real weights and keeps the
// choice in the kernel cache directory. Every shape makes the same sums; a shape whose result is off from the same
// product on the CPU (a compiler bug on that GPU) is never used, and if none is right the engine refuses to run.
static bool shape_ok(const Lin& L, cl_mem Y, int M, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b, double tol) {
    std::vector<float> y((size_t)M * L.N);
    CK(clEnqueueReadBuffer(q, Y, CL_TRUE, 0, y.size() * 4, y.data(), 0, nullptr, nullptr));
    for (int m = 0; m < M; m += M > 1 ? M - 1 : 1)
        for (int n = 0; n < L.N; n += 37) {
            double s = b[n], mag = fabs(b[n]);
            for (int k = 0; k < L.K; k++) {
                const double t = (double)x[(size_t)m * L.K + k] * w[(size_t)n * L.K + k];
                s += t;
                mag += fabs(t);
            }
            if (!(fabs(y[(size_t)m * L.N + n] - s) <= tol * mag + 1e-6)) return false;
        }
    return true;
}

// Returns false when the choice was already there.
static bool tune(const Lin& enc, const Lin& beam) {
    const std::string sig = dev_str(CL_DEVICE_NAME) + "|" + dev_str(CL_DRIVER_VERSION) + "|" + std::to_string(fnv(g_lin_src)) + "|" + std::to_string(enc.bits) + "|" + std::to_string(beam.bits);
    const std::string path = g_cache_dir + "/tune.txt";
    const char* env = getenv("TINYASR_TUNE");   // 1: time again
    if (!g_cache_dir.empty() && !(env && atoi(env))) {
        if (FILE* f = fopen(path.c_str(), "r")) {
            char line[1024] = {};
            const bool have = fgets(line, sizeof line, f) && std::string(line) == sig + "\n" &&
                              fscanf(f, "%d %d %d %d %d %d %d %d %d %d %d", &g_enc.r, &g_enc.lx, &g_enc.ly, &g_enc.half, &g_live.r, &g_live.lx, &g_live.ly, &g_live.half,
                                     &g_beam.r, &g_beam.lx, &g_beam.ly) == 11;
            fclose(f);
            if (have) return false;
        }
    }
    const double t0 = now_ms();
    auto pick = [&](const char* what, const Lin& L, int M, const std::vector<Shape>& cand) {
        std::vector<float> x((size_t)M * L.K), b = read_back<float>(L.b, L.N);
        uint32_t seed = 1;
        for (float& v : x) { seed = seed * 1664525u + 1013904223u; v = (float)(int32_t)seed / 2147483648.0f; }
        const std::vector<float> w = dense(L);
        cl_mem X = buf(x.size() * 4, x.data()), Y = buf((size_t)M * L.N * 4);
        std::vector<double> ms(cand.size(), 1e9);
        std::vector<bool> ok(cand.size(), false);
        const std::vector<float> zero((size_t)M * L.N, 0.0f);
        for (size_t c = 0; c < cand.size(); c++) {
            if ((size_t)cand[c].lx * cand[c].ly > std::min(g_max_wg, lin_kernel(L.bits, cand[c].r, cand[c].half).max_wg)) continue;
            CK(clEnqueueWriteBuffer(q, Y, CL_TRUE, 0, zero.size() * 4, zero.data(), 0, nullptr, nullptr));
            linear(cand[c], X, L.K, L, Y, L.N, M);
            ok[c] = shape_ok(L, Y, M, x, w, b, cand[c].half ? 1e-3 : 1e-5);
            if (!ok[c]) fprintf(stderr, "[tune] %s rows=%d wg=%dx%d%s gives WRONG results on this GPU, not used\n", what, cand[c].r, cand[c].lx, cand[c].ly, cand[c].half ? " fp16" : "");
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
            fprintf(stderr, "[tune] %s rows=%d wg=%dx%d%s %.2f ms%s\n", what, cand[c].r, cand[c].lx, cand[c].ly, cand[c].half ? " fp16" : "", ms[c], c == best ? "  <-" : "");
        return cand[best];
    };
    std::vector<Shape> shapes = {{8, 0, 0}, {8, 16, 4}, {8, 64, 1}, {4, 0, 0}, {4, 16, 4}, {4, 32, 2}, {4, 64, 1}, {4, 16, 8}, {2, 0, 0}, {2, 16, 4}, {2, 64, 1}};
    if (enc.bits == 4 && dev_str(CL_DEVICE_EXTENSIONS).find("cl_khr_fp16") != std::string::npos)
        for (Shape c : {Shape{4, 0, 0}, {4, 16, 4}, {4, 64, 1}, {4, 16, 8}}) { c.half = 1; shapes.push_back(c); }
    g_enc = pick("encoder", enc, 32, shapes);
    for (Shape c : {Shape{4, 16, 1}, {4, 32, 1}, {4, 16, 2}, {2, 32, 1}, {2, 32, 2}}) shapes.push_back(c);
    g_live = pick("live", enc, 8, shapes);
    g_beam = pick("beam", beam, 4, {{4, 0, 0}, {4, 64, 1}, {4, 128, 1}, {4, 32, 1}, {4, 16, 1}, {2, 0, 0}, {2, 64, 2}, {2, 32, 2}, {1, 0, 0}, {1, 64, 4}, {1, 16, 4}});
    fprintf(stderr, "[tune] took %.1f s\n", (now_ms() - t0) / 1e3);
    if (!g_cache_dir.empty()) {
        char s[128];
        snprintf(s, sizeof s, "\n%d %d %d %d %d %d %d %d %d %d %d\n", g_enc.r, g_enc.lx, g_enc.ly, g_enc.half, g_live.r, g_live.lx, g_live.ly, g_live.half, g_beam.r, g_beam.lx, g_beam.ly);
        const std::string out = sig + s;
        write_cache(path, out.data(), out.size());
    }
    return true;
}
