// Standalone benchmark of the 1-bit GEMV kernels with the real Bonsai layer shapes and synthetic
// weights. No model file needed. It times matrix kernels only, so its tokens/s figure is an upper
// bound from these kernels, NOT chat speed.
//
//   bench_q1_gemv sweep  [shape-filter]            explore configurations (batch 1)
//   bench_q1_gemv batch  [shape-filter]            explore batched configurations
//   bench_q1_gemv verify                           shipped path (src/q1_mali.cpp) against an fp64 CPU reference
//   bench_q1_gemv token <1.7B|4B> [M] [tokens]     all matrix products of one token, see run_token
//   bench_q1_gemv probe                            device facts + streaming read bandwidth
// Env: CFGS="m,rpl,wg,lf32,tile;..." overrides the list. KDIR=kernels, CDIR=bench.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../src/q1.h"
#include "../src/q1_mali.h"

#define CK(e, w) do { cl_int e_ = (e); if (e_) { fprintf(stderr, "CL %d at %s\n", e_, w); exit(4); } } while (0)

static cl_context C; static cl_command_queue Q; static cl_device_id D;
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static std::string slurp(const std::string& p) {
    std::ifstream f(p); if (!f) { fprintf(stderr, "missing %s\n", p.c_str()); exit(2); }
    std::stringstream s; s << f.rdbuf(); return s.str();
}
static cl_kernel kern(const std::string& file, const std::string& opts, const char* name, bool quiet = false) {
    static std::map<std::string, cl_program> cache;
    const std::string key = file + "|" + opts;
    cl_int e;
    if (!cache.count(key)) {
        const std::string src = slurp(file); const char* s = src.c_str();
        cl_program p = clCreateProgramWithSource(C, 1, &s, nullptr, &e); CK(e, "prog");
        e = clBuildProgram(p, 1, &D, opts.c_str(), nullptr, nullptr);
        if (e) {
            if (!quiet) { std::vector<char> l(8192); clGetProgramBuildInfo(p, D, CL_PROGRAM_BUILD_LOG, 8191, l.data(), nullptr);
                printf("  build failed %d: %s\n  %.600s\n", e, opts.c_str(), l.data()); }
            cache[key] = nullptr; clReleaseProgram(p); return nullptr;
        }
        cache[key] = p;
    }
    if (!cache[key]) return nullptr;
    cl_kernel k = clCreateKernel(cache[key], name, &e);
    return e ? nullptr : k;
}
static cl_mem buf(size_t n, const void* p = nullptr) {
    cl_int e; cl_mem m = clCreateBuffer(C, CL_MEM_READ_WRITE | (p ? CL_MEM_COPY_HOST_PTR : 0), n, (void*)p, &e);
    CK(e, "buffer"); return m;
}

struct Shape { const char* model; const char* name; int N, K, per_tok; };
static const Shape kShapes[] = {
    {"1.7B", "qkv",      4096, 2048, 28}, {"1.7B", "attn_out", 2048, 2048, 28},
    {"1.7B", "gate_up", 12288, 2048, 28}, {"1.7B", "down",     2048, 6144, 28},
    {"1.7B", "logits", 151669, 2048, 1},
    {"4B", "qkv",      6144, 2560, 36}, {"4B", "attn_out", 2560, 4096, 36},
    {"4B", "gate_up", 19456, 2560, 36}, {"4B", "down",     2560, 9728, 36},
    {"4B", "logits", 151669, 2560, 1},
};

struct Data {
    int N, K, M; size_t U;
    std::vector<uint32_t> bits; std::vector<uint16_t> scales;   // K-major
    std::vector<float> x; std::vector<double> ref;               // [M][K], [M][N]
    double rms = 0;
};
static Data make(int N, int K, int M) {
    Data d; d.N = N; d.K = K; d.M = M; d.U = K / 128;
    std::mt19937_64 r(1234 + N + K);
    d.bits.resize(d.U * N * 4); d.scales.resize(d.U * N);
    for (size_t i = 0; i + 1 < d.bits.size(); i += 2) { uint64_t v = r(); memcpy(&d.bits[i], &v, 8); }
    std::uniform_real_distribution<float> us(0.004f, 0.06f);
    for (auto& s : d.scales) s = float_to_half(us(r));
    std::normal_distribution<float> g(0.f, 1.f);
    d.x.resize((size_t)M * K);
    for (auto& v : d.x) v = g(r);
    for (int m = 0; m < M; ++m) for (int j = 0; j < 4; ++j) d.x[(size_t)m * K + r() % K] *= 40.f;  // outlier features
    d.ref.assign((size_t)M * N, 0.0);
    // fp64 reference through 256-entry byte tables
    std::vector<double> T(d.U * 16 * 256);
    for (int m = 0; m < M; ++m) {
        const float* x = &d.x[(size_t)m * K];
        for (size_t s = 0; s < d.U * 16; ++s) for (int b = 0; b < 256; ++b) {
            double a = 0; for (int i = 0; i < 8; ++i) a += (b >> i & 1) ? x[s * 8 + i] : -(double)x[s * 8 + i];
            T[s * 256 + b] = a;
        }
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t) th.emplace_back([&, t] {
            for (int n = t; n < N; n += 8) {
                double acc = 0;
                for (size_t u = 0; u < d.U; ++u) {
                    const uint8_t* b = (const uint8_t*)&d.bits[(u * N + n) * 4];
                    double p = 0; for (int i = 0; i < 16; ++i) p += T[(u * 16 + i) * 256 + b[i]];
                    acc += p * half_to_float(d.scales[u * N + n]);
                }
                d.ref[(size_t)m * N + n] = acc;
            }
        });
        for (auto& t : th) t.join();
    }
    for (double v : d.ref) d.rms += v * v;
    d.rms = std::sqrt(d.rms / d.ref.size());
    return d;
}
struct Err { double rel, mx; };
static Err check(const Data& d, cl_mem out) {
    std::vector<float> o((size_t)d.M * d.N);
    CK(clEnqueueReadBuffer(Q, out, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr), "read");
    double ss = 0, mx = 0;
    for (size_t i = 0; i < o.size(); ++i) { double e = fabs(o[i] - d.ref[i]); if (!(e < 1e30)) e = 1e30; ss += e * e; mx = std::max(mx, e); }
    return {std::sqrt(ss / o.size()) / d.rms, mx / d.rms};
}

struct Launch { cl_kernel k; cl_uint dim; size_t g[2], l[2]; bool has_l; };
struct Timing { double ev, wall, first; };   // ms per repetition: sum of GPU event times (median), wall
static Timing timeit(const std::vector<Launch>& L) {
    auto once = [&](std::vector<cl_event>* ev) {
        for (auto& a : L) { cl_event e; CK(clEnqueueNDRangeKernel(Q, a.k, a.dim, nullptr, a.g, a.has_l ? a.l : nullptr, 0, nullptr, &e), "nd"); ev->push_back(e); }
    };
    std::vector<cl_event> warm; double t0 = now_ms(); int nw = 0;
    while (now_ms() - t0 < 150) { once(&warm); CK(clFinish(Q), "finish"); ++nw; }   // also ramps the GPU clock
    for (auto e : warm) clReleaseEvent(e);
    const int reps = std::max(5, std::min(200, (int)(nw * 2)));
    std::vector<cl_event> ev; t0 = now_ms();
    for (int i = 0; i < reps; ++i) { once(&ev); clFlush(Q); }
    CK(clFinish(Q), "finish2");
    const double wall = (now_ms() - t0) / reps;
    std::vector<double> t, firsts;
    for (int i = 0; i < reps; ++i) {
        double s = 0;
        for (size_t j = 0; j < L.size(); ++j) {
            cl_ulong a = 0, b = 0; cl_event e = ev[i * L.size() + j];
            clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, 8, &a, nullptr);
            clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, 8, &b, nullptr);
            s += (b - a) * 1e-6; clReleaseEvent(e); if (j == 0) firsts.push_back((b - a) * 1e-6);
        }
        t.push_back(s);
    }
    std::sort(t.begin(), t.end()); std::sort(firsts.begin(), firsts.end());
    return {t[t.size() / 2], wall, firsts[firsts.size() / 2]};
}
template <class T> static void A(cl_kernel k, int i, const T& v) { CK(clSetKernelArg(k, i, sizeof(T), &v), "arg"); }

struct Cfg { int method, rpl, wg, lf32, tile; };
static std::vector<Cfg> env_cfgs(std::vector<Cfg> def) {
    const char* e = getenv("CFGS"); if (!e) return def;
    std::vector<Cfg> v; std::stringstream s(e); std::string t;
    while (std::getline(s, t, ';')) { Cfg c{}; if (sscanf(t.c_str(), "%d,%d,%d,%d,%d", &c.method, &c.rpl, &c.wg, &c.lf32, &c.tile) == 5) v.push_back(c); }
    return v;
}
static std::string kd() { const char* e = getenv("KDIR"); return e ? e : "kernels"; }
static std::string cd() { const char* e = getenv("CDIR"); return e ? e : "bench"; }
static size_t up(size_t a, size_t b) { return (a + b - 1) / b * b; }
static const char* kBaseOpts = "-DMB=8 -DBONSAI_SMALL_LMEM=1 -cl-fast-relaxed-math";

struct Gpu { cl_mem bits, scales, x, xsum, lut, out; std::vector<cl_mem> extra; };

static void report(const Shape& s, const char* name, const Timing& t, const Err& e, double gb, double base, int M) {
    printf("%-5s %-8s N=%-6d K=%-5d %-26s %8.3f ms ev (prep %.3f) %8.3f ms wall %6.2f GB/s %5.2fx  relrms %.2e max %.2e%s\n", s.model, s.name, s.N, s.K,
           name, t.ev / M, t.first / M, t.wall / M, gb / t.ev * 1e3 / 1e9, base > 0 ? base / (t.ev / M) : 1.0, e.rel, e.mx, e.rel > 2e-2 ? "  BAD" : "");
    fflush(stdout);
}

static void run_shape(const Shape& s, int MB, const std::vector<Cfg>& cfgs, std::map<std::string, double>& best, std::map<std::string, double>& basev) {
    const int N = s.N, K = s.K; const size_t U = K / 128;
    Data d = make(N, K, MB);
    const double bytes = (double)U * N * 18;
    Gpu g{};
    g.bits = buf(d.bits.size() * 4, d.bits.data()); g.scales = buf(d.scales.size() * 2, d.scales.data());
    g.x = buf(d.x.size() * 4, d.x.data()); g.xsum = buf((size_t)MB * K / 64 * 4);
    g.lut = buf((size_t)K / 4 * 16 * MB * 4); g.out = buf((size_t)MB * N * 4);
    const int zero = 0; double base = 0; const std::string key = std::string(s.model) + " " + s.name;
    const bool have_base = !getenv("NOBASE");
    if (have_base) {   // today's kernel, one token at a time
        cl_kernel kx = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_xsum"), k = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_gemv4");
        A(kx, 0, g.x); A(kx, 1, g.xsum); A(kx, 2, K);
        A(k, 0, g.bits); A(k, 1, g.scales); A(k, 2, g.x); A(k, 3, g.xsum); A(k, 4, g.out); A(k, 5, N); A(k, 6, K); A(k, 7, zero);
        Timing t = timeit({{kx, 1, {up(K / 64, 64)}, {64}, true}, {k, 1, {up(N, 256) / 4}, {64}, true}});
        Data d1 = d; d1.M = 1; d1.ref.resize(N);
        report(s, "q1_gemv4 (today)", t, check(d1, g.out), bytes, 0, 1);
        base = t.ev; basev[key] = base;
    }
    if (have_base && MB > 1) {
        cl_kernel kx = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_xsum_b"), k = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_gemv_b");
        if (MB <= 8) {
            A(kx, 0, g.x); A(kx, 1, g.xsum); A(kx, 2, K); A(kx, 3, MB);
            A(k, 0, g.bits); A(k, 1, g.scales); A(k, 2, g.x); A(k, 3, g.xsum); A(k, 4, g.out); A(k, 5, N); A(k, 6, K); A(k, 7, N); A(k, 8, zero); A(k, 9, MB);
            Timing t = timeit({{kx, 2, {(size_t)K / 64, (size_t)MB}, {}, false}, {k, 1, {up(N, 64)}, {64}, true}});
            char nm[40]; snprintf(nm, 40, "q1_gemv_b M=%d (today)", MB);
            report(s, nm, t, check(d, g.out), bytes, base, MB);
        }
    }
    for (const Cfg& c : cfgs) {
        char o[300], nm[80];
        snprintf(o, 300, "-DMETHOD=%d -DRPL=%d -DWG=%d -DLF32=%d -DTILE=%d -DMB=%d -DPL=%d -cl-fast-relaxed-math", c.method, c.rpl, c.wg, c.method >= 9 ? 0 : c.lf32, c.tile, MB,
                 c.method >= 9 ? c.lf32 : 8);
        const int PL = c.method >= 9 ? c.lf32 : 8;   // for the bit-plane methods the 4th field is the plane count
        static const char* mn[] = {"lut", "xor32", "xor16", "shuf", "dot8", "popc", "lutimg", "lut8", "lutw", "popc_h", "popc_hr", "popc_mad", "bdot", "bdotM", "bdotL1", "bdotL2", "lutH"};
        snprintf(nm, 80, "%s r%d wg%d %s%s%s", mn[c.method], c.rpl, c.wg, c.method >= 9 ? ("p" + std::to_string(c.lf32)).c_str() : c.method == 0 || c.method == 3 || c.method == 8 ? (c.lf32 ? "f32" : "f16") : "", c.tile ? " tile" : "",
                 MB > 1 ? (" M" + std::to_string(MB)).c_str() : "");
        std::vector<Launch> L; std::vector<cl_mem> tmp;
        cl_kernel kl = nullptr;
        const bool uses_lut = c.method == 0 || c.method == 3 || c.method == 6 || c.method == 8 || c.method == 16;
        if (c.method == 7) {
            kl = kern(cd() + "/q1_candidates.cl", o, "lut8"); if (!kl) continue;
            cl_mem l8 = buf((size_t)K / 8 * 256 * 2); tmp.push_back(l8);
            A(kl, 0, g.x); A(kl, 1, l8); A(kl, 2, K); A(kl, 3, MB);
            L.push_back({kl, 2, {(size_t)K / 8, 16}, {}, false});
        }
        cl_mem xq12 = nullptr, xs12 = nullptr;
        if (c.method >= 12 && c.method <= 15) {
            const bool par = c.method >= 13 && !getenv("QSER");
            kl = kern(cd() + "/q1_candidates.cl", o, par ? "quant_par" : "quant"); if (!kl) continue;
            xq12 = buf(U * MB * PL * 16); xs12 = buf(U * MB * 8); tmp.push_back(xq12); tmp.push_back(xs12);
            A(kl, 0, g.x); A(kl, 1, xq12); A(kl, 2, xs12); A(kl, 3, K); A(kl, 4, MB);
            if (par) L.push_back({kl, 2, {U * 32, (size_t)MB}, {32, 1}, true}); else L.push_back({kl, 2, {U, (size_t)MB}, {}, false});
        }
        if (uses_lut) {
            char ol[300]; snprintf(ol, 300, "-DMETHOD=0 -DRPL=1 -DWG=64 -DLF32=%d -DTILE=0 -DMB=%d -cl-fast-relaxed-math", c.method == 16 ? 0 : c.lf32, MB);
            kl = kern(kd() + "/q1_gemv_mali.cl", ol, "q1m_lut"); if (!kl) continue;
            A(kl, 0, g.x); A(kl, 1, g.lut); A(kl, 2, K); A(kl, 3, MB);
            L.push_back({kl, 2, {(size_t)K / 4, (size_t)MB}, {}, false});
        }
        cl_kernel k = c.method == 0 ? kern(kd() + "/q1_gemv_mali.cl", o, "q1m_gemv") : kern(cd() + "/q1_candidates.cl", o, "cand");
        if (!k) { printf("%s %s: not built\n", s.name, nm); continue; }
        size_t kmax = 0, priv = 0;
        clGetKernelWorkGroupInfo(k, D, CL_KERNEL_WORK_GROUP_SIZE, 8, &kmax, nullptr);
        cl_ulong pv = 0; clGetKernelWorkGroupInfo(k, D, CL_KERNEL_PRIVATE_MEM_SIZE, 8, &pv, nullptr); (void)priv;
        if (pv) printf("  [%s] private mem %llu (spill)\n", nm, (unsigned long long)pv);
        if (kmax < (size_t)c.wg) { printf("%s %s: max wg %zu\n", s.name, nm, kmax); continue; }
        cl_mem wb = g.bits, ws = g.scales, xin = g.x;
        if (uses_lut) xin = g.lut;
        if (c.method == 7) xin = tmp[0];
        const size_t T = (size_t)c.wg * c.rpl;
        if (c.tile) {
            const size_t Np = up(N, T); std::vector<uint32_t> b(U * Np * 4); std::vector<uint16_t> sc(U * Np);
            for (size_t u = 0; u < U; ++u) for (int n = 0; n < N; ++n) {
                const size_t i = (n / T) * T * U + u * T + n % T;
                memcpy(&b[i * 4], &d.bits[(u * N + n) * 4], 16); sc[i] = d.scales[u * N + n];
            }
            wb = buf(b.size() * 4, b.data()); ws = buf(sc.size() * 2, sc.data()); tmp.push_back(wb); tmp.push_back(ws);
        }
        if (c.method == 6) {
            cl_image_format f{CL_RGBA, CL_UNSIGNED_INT32}; cl_image_desc de{}; de.image_type = CL_MEM_OBJECT_IMAGE2D;
            de.image_width = N; de.image_height = U; cl_int e;
            wb = clCreateImage(C, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &f, &de, d.bits.data(), &e);
            if (e) { printf("%s %s: image %d\n", s.name, nm, e); continue; }
            tmp.push_back(wb);
        }
        cl_mem xs = xs12; if (xq12) xin = xq12;
        if (c.method == 4 || c.method == 5 || (c.method >= 9 && c.method <= 11)) {   // quantized on the host here: the GPU pass that would do it is not timed
            std::vector<int> q(K); std::vector<float> ss(U * 2); const float top = (float)((1 << (PL - 1)) - 1);
            for (size_t u = 0; u < U; ++u) {
                float mx = 1e-9f; for (int i = 0; i < 128; ++i) mx = std::max(mx, fabsf(d.x[u * 128 + i]));
                int sum = 0; for (int i = 0; i < 128; ++i) { int v = (int)lrintf(d.x[u * 128 + i] * top / mx); q[u * 128 + i] = v; sum += v; }
                ss[u * 2] = mx / top; ss[u * 2 + 1] = (float)sum;
            }
            xs = buf(ss.size() * 4, ss.data()); tmp.push_back(xs);
            if (c.method == 4) { std::vector<int8_t> q8(q.begin(), q.end()); xin = buf(K, q8.data()); }
            else {
                std::vector<uint32_t> pl(U * PL * 4, 0);
                for (int i = 0; i < K; ++i) for (int b = 0; b < PL; ++b)
                    if ((uint32_t)q[i] >> b & 1) pl[(i / 128) * PL * 4 + b * 4 + (i % 128) / 32] |= 1u << (i % 32);
                xin = buf(pl.size() * 4, pl.data());
            }
            tmp.push_back(xin);
        }
        A(k, 0, wb); A(k, 1, ws); A(k, 2, xin); A(k, 3, g.out); A(k, 4, N); A(k, 5, K); A(k, 6, N); A(k, 7, zero); A(k, 8, zero); A(k, 9, MB);
        if (xs) A(k, 10, xs);
        L.push_back({k, 1, {up(N, T) / c.rpl}, {(size_t)c.wg}, true});
        std::vector<float> nan((size_t)MB * N, NAN); CK(clEnqueueWriteBuffer(Q, g.out, CL_TRUE, 0, nan.size() * 4, nan.data(), 0, nullptr, nullptr), "nan");
        Timing t = timeit(L); Err e = check(d, g.out);
        report(s, nm, t, e, bytes, base, MB);
        if (e.rel < 2e-2) { const double v = t.ev / MB; if (!best.count(key) || v < best[key]) best[key] = v; }
        for (auto m : tmp) clReleaseMemObject(m);
        clReleaseKernel(k); if (kl) clReleaseKernel(kl);
    }
    for (cl_mem m : {g.bits, g.scales, g.x, g.xsum, g.lut, g.out}) clReleaseMemObject(m);
}

// ---- token mode: every matrix product of one token (or MB prompt tokens), all layers with their own
// weights, queued back to back like the engine does. This is the honest upper bound: the GPU clock and
// the launch gaps are those of a real token. TOKCFG="m,rpl,wg,bits,tile" for all shapes, or
// "qkv=..;attn_out=..;gate_up=..;down=..;logits=.."; several sets separated by '|'. m=-1 is today's kernel.
struct TW { cl_mem bits, scales; };
static void run_token(const char* model, int MB, int ntok) {
    std::vector<const Shape*> sh; for (const Shape& s : kShapes) if (!strcmp(s.model, model)) sh.push_back(&s);
    const int layers = sh[0]->per_tok; std::vector<std::vector<TW>> w(5); double bytes = 0;
    size_t maxK = 0, maxN = 0; std::mt19937_64 r(7); std::vector<uint64_t> rnd;
    for (int i = 0; i < 5; ++i) {
        const size_t units = (size_t)sh[i]->N * (sh[i]->K / 128); maxK = std::max(maxK, (size_t)sh[i]->K); maxN = std::max(maxN, (size_t)sh[i]->N);
        rnd.resize(units * 2); for (auto& v : rnd) v = r();
        std::vector<uint16_t> sc(units, float_to_half(0.02f));
        for (int l = 0; l < sh[i]->per_tok; ++l) { w[i].push_back({buf(units * 16, rnd.data()), buf(units * 2, sc.data())}); bytes += units * 18.0; }
    }
    std::vector<float> x(maxK * MB); std::normal_distribution<float> g(0, 1); for (auto& v : x) v = g(r);
    cl_mem bx = buf(x.size() * 4, x.data()), xsum = buf(maxK * MB), xq = buf(maxK * MB * 2 * 2), xs = buf(maxK / 128 * 8 * MB), lut = buf(maxK / 4 * 16 * MB * 4), out = buf(std::max(maxN, (size_t)1) * MB * 4);
    printf("Bonsai %s: %.0f MB of weights per pass, %d layers, %d token(s) per pass\n", model, bytes / 1e6, layers, MB);
    std::string all = getenv("TOKCFG") ? getenv("TOKCFG") : "-1,0,0,0,0"; std::stringstream sets(all); std::string one; double base = 0; const int zero = 0;
    while (std::getline(sets, one, '|')) {
        if (one.compare(0, 4, "ship") == 0) {            // src/q1_mali.cpp as the engine uses it
            Q1Mali mali; setenv("BONSAI_MALI_CHECK", "0", 1);
            if (!mali.init(C, D, Q, kd(), false, (int)maxK, MB)) { printf("  ship: inactive\n"); continue; }
            Q1Mali::Geom fg{0, 0, 0}; if (sscanf(one.c_str(), "ship:%d,%d,%d", &fg.rpl, &fg.wg, &fg.wpt) == 3) mali.force_geom(fg);
            std::vector<std::pair<int, cl_event>> ev; ev.reserve(100000); int cur = 0, nl = 0;
            mali.on_launch = [&](cl_kernel k) { char nm[64]; clGetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, 64, nm, nullptr); ++nl; ev.push_back({strstr(nm, "gemv") ? cur : 5, nullptr}); return &ev.back().second; };
            double sum[5] = {0}, prep = 0, wall = 0; bool good = true;
            for (int pass = 0; pass < 2 && good; ++pass) {
                ev.clear(); const double t0 = now_ms();
                for (int t = 0; t < (pass ? ntok : 2); ++t) {
                    for (int l = 0; l <= layers; ++l) {
                        for (int i = (l < layers ? 0 : 4); i < (l < layers ? 4 : 5); ++i) { cur = i; const TW& tw = w[i][l < layers ? l : 0];
                            mali.set_input(bx, sh[i]->K, MB); good = good && mali.gemv(tw.bits, tw.scales, out, sh[i]->N, sh[i]->K, sh[i]->N, 0, 0, MB, nullptr); }
                        clFlush(Q);
                    }
                    CK(clFinish(Q), "tfinish");
                }
                wall = (now_ms() - t0) / ntok;
                for (auto& pe : ev) { if (!pe.second) continue; cl_ulong a = 0, b = 0; clGetEventProfilingInfo(pe.second, CL_PROFILING_COMMAND_START, 8, &a, nullptr); clGetEventProfilingInfo(pe.second, CL_PROFILING_COMMAND_END, 8, &b, nullptr);
                    if (pass) { if (pe.first == 5) prep += (b - a) * 1e-6; else sum[pe.first] += (b - a) * 1e-6; } clReleaseEvent(pe.second); }
            }
            if (!good) { printf("  %s: failed\n", one.c_str()); continue; }
            double tot = prep; for (double v : sum) tot += v; tot /= ntok * MB; prep /= ntok * MB; if (base == 0) base = wall / MB;
            printf("  %-40s GPU %7.2f ms/token, wall %7.2f ms/token = %6.2f tok/s bound (%.2fx) | ms/call:", one.c_str(), tot, wall / MB, 1e3 * MB / wall, base / (wall / MB));
            for (int i = 0; i < 5; ++i) printf(" %s %.3f", sh[i]->name, sum[i] / (ntok * sh[i]->per_tok)); printf(" prep total %.2f\n", prep); fflush(stdout);
            continue;
        }
        Cfg c[5]; bool ok = true;
        for (int i = 0; i < 5; ++i) {
            std::string t = one; size_t q = one.find(std::string(sh[i]->name) + "="); if (q != std::string::npos) t = one.substr(q + strlen(sh[i]->name) + 1);
            if (sscanf(t.c_str(), "%d,%d,%d,%d,%d", &c[i].method, &c[i].rpl, &c[i].wg, &c[i].lf32, &c[i].tile) != 5) ok = false;
        }
        if (!ok) { printf("bad TOKCFG %s\n", one.c_str()); continue; }
        struct P { cl_kernel prep, k; } k[5]; 
        for (int i = 0; i < 5 && ok; ++i) {
            const int K = sh[i]->K, N = sh[i]->N; char o[300];
            snprintf(o, 300, "-DMETHOD=%d -DRPL=%d -DWG=%d -DLF32=%d -DTILE=0 -DMB=%d -DPL=%d -cl-fast-relaxed-math", c[i].method, c[i].rpl, c[i].wg, c[i].method >= 9 ? 0 : c[i].lf32, MB, c[i].method >= 9 ? c[i].lf32 : 8);
            if (c[i].method == -1) { k[i] = {kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_xsum"), kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_gemv4")};
                A(k[i].prep, 0, bx); A(k[i].prep, 1, xsum); A(k[i].prep, 2, K); A(k[i].k, 2, bx); A(k[i].k, 3, xsum); A(k[i].k, 4, out); A(k[i].k, 5, N); A(k[i].k, 6, K); A(k[i].k, 7, zero); continue; }
            const bool l = c[i].method == 0;
            k[i] = {l ? kern(kd() + "/q1_gemv_mali.cl", o, "q1m_lut") : kern(cd() + "/q1_candidates.cl", o, "quant_par"), l ? kern(kd() + "/q1_gemv_mali.cl", o, "q1m_gemv") : kern(cd() + "/q1_candidates.cl", o, "cand")};
            if (!k[i].prep || !k[i].k) { ok = false; break; }
            if (l) { A(k[i].prep, 0, bx); A(k[i].prep, 1, lut); A(k[i].prep, 2, K); A(k[i].prep, 3, MB); } else { A(k[i].prep, 0, bx); A(k[i].prep, 1, xq); A(k[i].prep, 2, xs); A(k[i].prep, 3, K); A(k[i].prep, 4, MB); A(k[i].k, 10, xs); }
            cl_kernel kk = k[i].k; A(kk, 2, l ? lut : xq); A(kk, 3, out); A(kk, 4, N); A(kk, 5, K); A(kk, 6, N); A(kk, 7, zero); A(kk, 8, zero); A(kk, 9, MB);
        }
        if (!ok) { printf("%s: not built\n", one.c_str()); continue; }
        double sum[5] = {0}, prep = 0, wall = 0;
        for (int pass = 0; pass < 2; ++pass) {           // pass 0 warms up
            std::vector<std::pair<int, cl_event>> ev; const double t0 = now_ms();
            for (int t = 0; t < (pass ? ntok : 2); ++t) {
                for (int l = 0; l <= layers; ++l) {
                    for (int i = (l < layers ? 0 : 4); i < (l < layers ? 4 : 5); ++i) {
                        const size_t K = sh[i]->K, N = sh[i]->N; cl_event e; size_t g1[2], l1[2]; cl_uint dim = 2;
                        if (c[i].method == -1) { g1[0] = up(K / 64, 64); l1[0] = 64; dim = 1; } else if (c[i].method == 0) { g1[0] = K / 4; g1[1] = MB; } else { g1[0] = K / 128 * 32; g1[1] = MB; l1[0] = 32; l1[1] = 1; }
                        CK(clEnqueueNDRangeKernel(Q, k[i].prep, dim, nullptr, g1, c[i].method == 0 ? nullptr : l1, 0, nullptr, &e), "tprep"); ev.push_back({5, e});
                        const TW& tw = w[i][l < layers ? l : 0]; A(k[i].k, 0, tw.bits); A(k[i].k, 1, tw.scales);
                        size_t gg = c[i].method == -1 ? up(N, 256) / 4 : up(N, (size_t)c[i].wg * c[i].rpl) / c[i].rpl, ll = c[i].method == -1 ? 64 : c[i].wg;
                        CK(clEnqueueNDRangeKernel(Q, k[i].k, 1, nullptr, &gg, &ll, 0, nullptr, &e), "tgemv"); ev.push_back({i, e});
                    }
                    clFlush(Q);
                }
                CK(clFinish(Q), "tfinish");
            }
            wall = (now_ms() - t0) / ntok;
            for (auto& pe : ev) { cl_ulong a = 0, b = 0; clGetEventProfilingInfo(pe.second, CL_PROFILING_COMMAND_START, 8, &a, nullptr); clGetEventProfilingInfo(pe.second, CL_PROFILING_COMMAND_END, 8, &b, nullptr);
                if (pass) { if (pe.first == 5) prep += (b - a) * 1e-6; else sum[pe.first] += (b - a) * 1e-6; } clReleaseEvent(pe.second); }
        }
        double tot = prep; for (double v : sum) tot += v; tot /= ntok * MB; prep /= ntok * MB; if (base == 0) base = wall / MB;
        printf("  %-40s GPU %7.2f ms/token, wall %7.2f ms/token = %6.2f tok/s bound (%.2fx) | ms/call:", one.c_str(), tot, wall / MB, 1e3 * MB / wall, base / (wall / MB));
        for (int i = 0; i < 5; ++i) printf(" %s %.3f", sh[i]->name, sum[i] / (ntok * sh[i]->per_tok)); printf(" prep total %.2f\n", prep); fflush(stdout);
    }
}

// Every layer shape, 1 to 8 tokens, through Q1Mali with its first-use check on, against fp64 on the CPU.
static int run_verify(const std::string& filt) {
    int bad = 0; const int zero = 0;
    for (const Shape& s : kShapes) {
        const std::string key = std::string(s.model) + " " + s.name; if (!filt.empty() && key.find(filt) == std::string::npos) continue;
        for (int M : {1, 2, 3, 4, 8}) {
            if (s.N > 100000 && M > 1) continue;         // logits are only ever computed for one token
            Data d = make(s.N, s.K, M); const int N = s.N, K = s.K;
            cl_mem bits = buf(d.bits.size() * 4, d.bits.data()), sc = buf(d.scales.size() * 2, d.scales.data()), x = buf(d.x.size() * 4, d.x.data()), xsum = buf((size_t)K / 64 * 4 * 8);
            unsetenv("BONSAI_MALI_CHECK"); Q1Mali mali; if (!mali.init(C, D, Q, kd(), false, K, M)) { printf("inactive on this GPU\n"); return 1; }
            auto legacy = [&](int off, int rows) { return [&, off, rows](cl_mem o) {
                cl_kernel kx = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_xsum_b"), k = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_gemv_b");
                A(kx, 0, x); A(kx, 1, xsum); A(kx, 2, K); A(kx, 3, M); A(k, 0, bits); A(k, 1, sc); A(k, 2, x); A(k, 3, xsum); A(k, 4, o); A(k, 5, rows); A(k, 6, K); A(k, 7, N); A(k, 8, off); A(k, 9, M);
                size_t g[2] = {(size_t)K / 64, (size_t)M}, gg = up(rows, 64), l = 64;
                return clEnqueueNDRangeKernel(Q, kx, 2, nullptr, g, nullptr, 0, nullptr, nullptr) == 0 && clEnqueueNDRangeKernel(Q, k, 1, nullptr, &gg, &l, 0, nullptr, nullptr) == 0; }; };
            (void)zero;
            // whole tensor, then the slice [N/4, N/4 + N/2) as the batched engine path reads fused tensors
            for (int part = 0; part < 2; ++part) {
                const int off = part ? N / 4 : 0, rows = part ? N / 2 : N; Data e; e.N = rows; e.K = K; e.M = M; e.ref.resize((size_t)M * rows); 
                for (int m = 0; m < M; ++m) for (int n = 0; n < rows; ++n) { double v = d.ref[(size_t)m * N + off + n]; e.ref[(size_t)m * rows + n] = v; e.rms += v * v; }
                e.rms = std::sqrt(e.rms / e.ref.size());
                std::vector<float> nan((size_t)M * rows, NAN); cl_mem out = buf(nan.size() * 4, nan.data());
                mali.set_input(x, K, M); const bool a = mali.gemv(bits, sc, out, rows, K, N, off, 0, M, legacy(off, rows));      // checked call
                CK(clEnqueueWriteBuffer(Q, out, CL_TRUE, 0, nan.size() * 4, nan.data(), 0, nullptr, nullptr), "nan");
                mali.set_input(x, K, M); const bool b = mali.gemv(bits, sc, out, rows, K, N, off, 0, M, nullptr);                 // normal call
                const Err er = check(e, out); const bool good = a && b && er.rel < 3e-2; bad += !good;
                printf("verify %-5s %-8s N=%-6d K=%-5d rows %d+%d M=%d: relrms %.2e max %.2e %s\n", s.model, s.name, N, K, off, rows, M, er.rel, er.mx, good ? "ok" : "FAIL"); fflush(stdout);
                clReleaseMemObject(out);
            }
            for (cl_mem m : {bits, sc, x, xsum}) clReleaseMemObject(m);
        }
    }
    printf("verify: %d failure(s)\n", bad); return bad != 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "sweep", filt = argc > 2 ? argv[2] : "";
    cl_platform_id P; cl_int e; CK(clGetPlatformIDs(1, &P, nullptr), "platform");
    CK(clGetDeviceIDs(P, CL_DEVICE_TYPE_GPU, 1, &D, nullptr), "device");
    C = clCreateContext(nullptr, 1, &D, nullptr, nullptr, &e); CK(e, "ctx");
    Q = clCreateCommandQueue(C, D, CL_QUEUE_PROFILING_ENABLE, &e); CK(e, "queue");
    char nm[256] = {0}, dr[256] = {0}, ver[256] = {0}; cl_uint cu = 0, mhz = 0; cl_ulong gm = 0; size_t wg = 0;
    clGetDeviceInfo(D, CL_DEVICE_NAME, 255, nm, nullptr); clGetDeviceInfo(D, CL_DRIVER_VERSION, 255, dr, nullptr);
    clGetDeviceInfo(D, CL_DEVICE_VERSION, 255, ver, nullptr); clGetDeviceInfo(D, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &cu, nullptr);
    clGetDeviceInfo(D, CL_DEVICE_MAX_CLOCK_FREQUENCY, 4, &mhz, nullptr); clGetDeviceInfo(D, CL_DEVICE_GLOBAL_MEM_SIZE, 8, &gm, nullptr);
    clGetDeviceInfo(D, CL_DEVICE_MAX_WORK_GROUP_SIZE, 8, &wg, nullptr);
    printf("device %s | %s | %s | cu %u | %u MHz | mem %.0f MB | max wg %zu\n", nm, dr, ver, cu, mhz, gm / 1048576.0, wg);
    if (mode == "probe") {
        std::vector<char> ex(16384); clGetDeviceInfo(D, CL_DEVICE_EXTENSIONS, ex.size() - 1, ex.data(), nullptr); printf("ext %s\n", ex.data());
        const int total = 64 * 1024 * 1024 / 16; cl_mem b = buf((size_t)total * 16), o = buf(1 << 20);
        cl_kernel k = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_read_seq"); A(k, 0, b); A(k, 1, o); A(k, 2, total);
        Timing t = timeit({{k, 1, {65536}, {64}, true}}); printf("read_seq 64 MB: %.3f ms = %.2f GB/s\n", t.ev, total * 16.0 / t.ev / 1e6);
        return 0;
    }
    if (mode == "verify") return run_verify(filt);
    if (mode == "token") { run_token(argc > 2 ? argv[2] : "1.7B", argc > 3 ? atoi(argv[3]) : 1, argc > 4 ? atoi(argv[4]) : 10); return 0; }
    const int MB = mode == "batch" ? (argc > 3 ? atoi(argv[3]) : 4) : 1;
    std::vector<Cfg> def = MB > 1 ? std::vector<Cfg>{{0, 1, 64, 0, 0}, {0, 2, 64, 0, 0}, {0, 4, 64, 0, 0}, {0, 1, 64, 1, 0}, {0, 2, 64, 1, 0}}
        : std::vector<Cfg>{{0, 1, 64, 0, 0}, {0, 2, 64, 0, 0}, {0, 4, 64, 0, 0}, {0, 8, 64, 0, 0}, {0, 4, 16, 0, 0}, {0, 4, 32, 0, 0}, {0, 4, 128, 0, 0},
                           {0, 2, 64, 1, 0}, {0, 4, 64, 1, 0}, {0, 4, 64, 0, 1}, {0, 4, 16, 0, 1}, {1, 2, 64, 0, 0}, {1, 4, 64, 0, 0}, {2, 2, 64, 0, 0}, {2, 4, 64, 0, 0},
                           {3, 4, 64, 1, 0}, {3, 8, 64, 1, 0}, {4, 4, 64, 0, 0}, {4, 2, 64, 0, 0}, {5, 2, 64, 0, 0}, {5, 4, 64, 0, 0}, {5, 8, 64, 0, 0}, {6, 4, 64, 0, 0}};
    auto cfgs = env_cfgs(def);
    std::map<std::string, double> best, base;
    for (const Shape& s : kShapes) {
        const std::string key = std::string(s.model) + " " + s.name;
        if (!filt.empty() && filt != "all") { bool ok = false; std::stringstream fs(filt); std::string f; while (std::getline(fs, f, '/')) if (key.find(f) != std::string::npos) ok = true; if (!ok) continue; }
        run_shape(s, MB, cfgs, best, base);
    }
    for (const char* m : {"1.7B", "4B"}) {
        double a = 0, b = 0; int n = 0;
        for (const Shape& s : kShapes) if (!strcmp(s.model, m)) { const std::string k = std::string(m) + " " + s.name;
            if (best.count(k)) { a += base[k] * s.per_tok; b += best[k] * s.per_tok; ++n; } }
        if (n == 5) printf("UPPER BOUND from matrix kernels only (not chat speed) Bonsai %s: today %.1f ms/token = %.2f tok/s, best of list %.1f ms/token = %.2f tok/s%s\n",
                           m, a, 1e3 / a, b, 1e3 / b, MB > 1 ? " (prompt reading, logits included)" : "");
    }
}
