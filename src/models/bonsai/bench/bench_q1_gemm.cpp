// Standalone check + timing of the prompt GEMM (kernels/q1_gemm.cl) against today's decode GEMV
// (q1_gemv4) run once per token. Real Bonsai layer shapes, synthetic weights and activations.
// Every output float is compared bit for bit with q1_gemv4's.
//
//   bench_q1_gemm [shape-filter] [M list, default 16,32,64]
// Env: CFGS="bf,RN,RM;..." (bf 0/1/2 and the tile of kernel q1_gemm_r<RN>m<RM>, see bench/gen_q1_gemm.py), KDIR=kernels.
// Build: bench/build_bench.sh-style, see bench/build_gemm_bench.sh.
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
#include <vector>

#include "../src/q1.h"

#define CK(e, w) do { cl_int e_ = (e); if (e_) { fprintf(stderr, "CL %d at %s\n", e_, w); exit(4); } } while (0)

static cl_context C; static cl_command_queue Q; static cl_device_id D;
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static std::string slurp(const std::string& p) {
    std::ifstream f(p); if (!f) { fprintf(stderr, "missing %s\n", p.c_str()); exit(2); }
    std::stringstream s; s << f.rdbuf(); return s.str();
}
static cl_kernel kern(const std::string& file, const std::string& opts, const char* name) {
    static std::map<std::string, cl_program> cache;
    const std::string key = file + "|" + opts;
    cl_int e;
    if (!cache.count(key)) {
        const std::string src = slurp(file); const char* s = src.c_str();
        cl_program p = clCreateProgramWithSource(C, 1, &s, nullptr, &e); CK(e, "prog");
        e = clBuildProgram(p, 1, &D, opts.c_str(), nullptr, nullptr);
        if (e) {
            std::vector<char> l(65536, 0); clGetProgramBuildInfo(p, D, CL_PROGRAM_BUILD_LOG, 65535, l.data(), nullptr);
            printf("  build failed %d: %s\n  %.3000s\n", e, opts.c_str(), l.data());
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
template <class T> static void A(cl_kernel k, int i, const T& v) { CK(clSetKernelArg(k, i, sizeof(T), &v), "arg"); }
static size_t up(size_t a, size_t b) { return (a + b - 1) / b * b; }
static std::string kd() { const char* e = getenv("KDIR"); return e ? e : "kernels"; }
static const char* kBaseOpts = "-DMB=8 -cl-fast-relaxed-math";

struct Launch { cl_kernel k; cl_uint dim; size_t g[2], l[2]; };
// ms per repetition (GPU event time summed over the launches, median) and wall
static std::pair<double, double> timeit(const std::vector<Launch>& L) {
    auto once = [&](std::vector<cl_event>* ev) {
        for (auto& a : L) { cl_event e; CK(clEnqueueNDRangeKernel(Q, a.k, a.dim, nullptr, a.g, a.l[0] ? a.l : nullptr, 0, nullptr, &e), "nd"); ev->push_back(e); }
    };
    std::vector<cl_event> warm; double t0 = now_ms(); int nw = 0;
    while (now_ms() - t0 < 200 || nw < 2) { once(&warm); CK(clFinish(Q), "finish"); ++nw; }
    for (auto e : warm) clReleaseEvent(e);
    const int reps = std::max(3, std::min(50, nw));
    std::vector<cl_event> ev; t0 = now_ms();
    for (int i = 0; i < reps; ++i) { once(&ev); clFlush(Q); }
    CK(clFinish(Q), "finish2");
    const double wall = (now_ms() - t0) / reps;
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        double s = 0;
        for (size_t j = 0; j < L.size(); ++j) {
            cl_ulong a = 0, b = 0; cl_event e = ev[i * L.size() + j];
            clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, 8, &a, nullptr);
            clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, 8, &b, nullptr);
            s += (b - a) * 1e-6; clReleaseEvent(e);
        }
        t.push_back(s);
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], wall};
}

struct Shape { const char* model; const char* name; int N, K, per_tok; };
static const Shape kShapes[] = {
    {"1.7B", "qkv", 4096, 2048, 28}, {"1.7B", "attn_out", 2048, 2048, 28},
    {"1.7B", "gate_up", 12288, 2048, 28}, {"1.7B", "down", 2048, 6144, 28},
    {"4B", "qkv", 6144, 2560, 36}, {"4B", "attn_out", 2560, 4096, 36},
    {"4B", "gate_up", 19456, 2560, 36}, {"4B", "down", 2560, 9728, 36},
};
struct Cfg { std::string k; int rn, rm; };

int main(int argc, char** argv) {
    const std::string filt = argc > 1 ? argv[1] : "4B";
    std::vector<int> Ms; { std::stringstream s(argc > 2 ? argv[2] : "16,32,64"); std::string t; while (std::getline(s, t, ',')) Ms.push_back(atoi(t.c_str())); }
    std::vector<Cfg> cfgs;
    { std::string e = getenv("CFGS") ? getenv("CFGS") : "0,4,2;1,4,2;2,4,2;0,2,4;0,4,3;0,2,3;0,1,8;0,8,1;0,8,2;0,4,4;0,2,2;0,4,1";
      std::stringstream s(e); std::string t;
      while (std::getline(s, t, ';')) { char nm[64]; Cfg c; if (sscanf(t.c_str(), "%63[^,],%d,%d", nm, &c.rn, &c.rm) == 3) { c.k = nm; cfgs.push_back(c); } } }
    cl_platform_id P; cl_int e; CK(clGetPlatformIDs(1, &P, nullptr), "platform");
    CK(clGetDeviceIDs(P, getenv("CLCPU") ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU, 1, &D, nullptr), "device");
    C = clCreateContext(nullptr, 1, &D, nullptr, nullptr, &e); CK(e, "ctx");
    Q = clCreateCommandQueue(C, D, CL_QUEUE_PROFILING_ENABLE, &e); CK(e, "queue");
    char nm[256] = {0}, dr[256] = {0}; cl_ulong lm = 0;
    clGetDeviceInfo(D, CL_DEVICE_NAME, 255, nm, nullptr); clGetDeviceInfo(D, CL_DRIVER_VERSION, 255, dr, nullptr);
    clGetDeviceInfo(D, CL_DEVICE_LOCAL_MEM_SIZE, 8, &lm, nullptr);
    printf("device %s | %s | local %llu\n", nm, dr, (unsigned long long)lm);

    std::map<std::string, double> base_ms, best_ms; std::map<std::string, std::string> best_cfg;
    for (const Shape& s : kShapes) {
        if (filt != "all" && filt != s.model && std::string(s.model) + "/" + s.name != filt) continue;
        const int N = s.N, K = s.K; const size_t U = K / 128;
        std::mt19937_64 r(1234 + N + K);
        std::vector<uint32_t> bits(U * N * 4); std::vector<uint16_t> sc(U * N);
        for (size_t i = 0; i + 1 < bits.size(); i += 2) { uint64_t v = r(); memcpy(&bits[i], &v, 8); }
        std::uniform_real_distribution<float> us(0.004f, 0.06f);
        for (auto& v : sc) v = float_to_half(us(r));
        cl_mem gb = buf(bits.size() * 4, bits.data()), gs = buf(sc.size() * 2, sc.data());
        for (int M : Ms) {
            std::normal_distribution<float> g(0.f, 1.f);
            std::vector<float> x((size_t)M * K); for (auto& v : x) v = g(r);
            for (int m = 0; m < M; ++m) for (int j = 0; j < 4; ++j) x[(size_t)m * K + r() % K] *= 40.f;
            // reference: q1_xsum + q1_gemv4 per token, separate buffers
            std::vector<cl_mem> xm(M), xsm(M), om(M); std::vector<Launch> L;
            cl_kernel kx = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_xsum");
            for (int m = 0; m < M; ++m) {
                xm[m] = buf((size_t)K * 4, &x[(size_t)m * K]); xsm[m] = buf((size_t)K / 64 * 4); om[m] = buf((size_t)N * 4);
                cl_kernel a = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_xsum"), k = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_gemv4");
                const int zero = 0;
                A(a, 0, xm[m]); A(a, 1, xsm[m]); A(a, 2, K);
                A(k, 0, gb); A(k, 1, gs); A(k, 2, xm[m]); A(k, 3, xsm[m]); A(k, 4, om[m]); A(k, 5, N); A(k, 6, K); A(k, 7, zero);
                L.push_back({a, 1, {up(K / 64, 64)}, {64}}); L.push_back({k, 1, {up(N, 256) / 4}, {64}});
            }
            (void)kx;
            auto tb = timeit(L);
            std::vector<float> ref((size_t)M * N);
            for (int m = 0; m < M; ++m) CK(clEnqueueReadBuffer(Q, om[m], CL_TRUE, 0, (size_t)N * 4, &ref[(size_t)m * N], 0, nullptr, nullptr), "rref");
            double rms = 0; for (float v : ref) rms += (double)v * v; rms = std::sqrt(rms / ref.size());
            const std::string key = std::string(s.model) + " " + s.name + " M" + std::to_string(M);
            base_ms[key] = tb.first / M;
            printf("%-4s %-8s N=%-6d K=%-5d M=%-3d %-22s %8.3f ms/token (wall %.3f)\n", s.model, s.name, N, K, M, "q1_gemv4 x M (today)", tb.first / M, tb.second / M);
            for (auto* l : {&L}) for (auto& a : *l) clReleaseKernel(a.k);
            // candidates
            cl_mem X = buf(x.size() * 4, x.data()), XS = buf((size_t)M * K / 64 * 4), O = buf((size_t)M * N * 4);
            cl_kernel kxb = kern(kd() + "/q1_gemv.cl", kBaseOpts, "q1_xsum_b");
            A(kxb, 0, X); A(kxb, 1, XS); A(kxb, 2, K); A(kxb, 3, M);
            for (const Cfg& c : cfgs) {
                char o[200]; snprintf(o, 200, "-DBF=%s -DMB=8 -cl-fast-relaxed-math", c.k.c_str());
                char kn[64]; snprintf(kn, 64, "q1_gemm_r%dm%d", c.rn, c.rm);
                cl_kernel k = kern(kd() + "/q1_gemm.cl", o, kn);
                char cn[64]; snprintf(cn, 64, "bf%s RN%d RM%d", c.k.c_str(), c.rn, c.rm);
                if (!k) { printf("     %s: not built\n", cn); continue; }
                cl_ulong pv = 0; clGetKernelWorkGroupInfo(k, D, CL_KERNEL_PRIVATE_MEM_SIZE, 8, &pv, nullptr);
                const int zero = 0;
                A(k, 0, gb); A(k, 1, gs); A(k, 2, X); A(k, 3, XS); A(k, 4, O); A(k, 5, N); A(k, 6, K); A(k, 7, N); A(k, 8, zero); A(k, 9, M); A(k, 10, N);
                std::vector<float> nanv((size_t)M * N, NAN);
                CK(clEnqueueWriteBuffer(Q, O, CL_TRUE, 0, nanv.size() * 4, nanv.data(), 0, nullptr, nullptr), "nan");
                const size_t g1 = (N + 64 * c.rn - 1) / (64 * c.rn), g0 = (size_t)(M + c.rm - 1) / c.rm * 64;
                auto tc = timeit({{kxb, 2, {(size_t)K / 64, (size_t)M}, {0, 0}}, {k, 2, {g0, g1}, {64, 1}}});
                std::vector<float> o2((size_t)M * N);
                CK(clEnqueueReadBuffer(Q, O, CL_TRUE, 0, o2.size() * 4, o2.data(), 0, nullptr, nullptr), "rc");
                size_t diff = 0; double mx = 0;
                for (size_t i = 0; i < o2.size(); ++i) {
                    if (memcmp(&o2[i], &ref[i], 4)) { ++diff; double d = fabs((double)o2[i] - ref[i]); if (!(d < 1e30)) d = 1e30; mx = std::max(mx, d); }
                }
                printf("%-4s %-8s N=%-6d K=%-5d M=%-3d %-22s %8.3f ms/token (wall %.3f) %5.2fx  bits-differ %zu/%zu (max %.2e rel)%s\n",
                       s.model, s.name, N, K, M, cn, tc.first / M, tc.second / M, (tb.first / M) / (tc.first / M), diff, o2.size(), mx / rms,
                       pv ? (" SPILL " + std::to_string(pv)).c_str() : "");
                fflush(stdout);
                if (!best_ms.count(key) || tc.first / M < best_ms[key]) { best_ms[key] = tc.first / M; best_cfg[key] = std::string(cn) + (diff ? " (NOT exact)" : " (exact)"); }
                clReleaseKernel(k);
            }
            clReleaseKernel(kxb);
            for (cl_mem m : {X, XS, O}) clReleaseMemObject(m);
            for (int m = 0; m < M; ++m) { clReleaseMemObject(xm[m]); clReleaseMemObject(xsm[m]); clReleaseMemObject(om[m]); }
        }
        clReleaseMemObject(gb); clReleaseMemObject(gs);
    }
    for (const char* mdl : {"1.7B", "4B"}) for (int M : Ms) {
        double a = 0, b = 0; int n = 0; std::string cf;
        for (const Shape& s : kShapes) if (!strcmp(s.model, mdl)) {
            const std::string key = std::string(mdl) + " " + s.name + " M" + std::to_string(M);
            if (base_ms.count(key) && best_ms.count(key)) { a += base_ms[key] * s.per_tok; b += best_ms[key] * s.per_tok; ++n; cf += std::string(" ") + s.name + "=" + best_cfg[key]; }
        }
        if (n == 4) printf("MATRIX-ONLY Bonsai %s M=%d: today %.1f ms/token (%.1f tok/s), best %.1f ms/token (%.1f tok/s) %.2fx |%s\n",
                           mdl, M, a, 1e3 / a, b, 1e3 / b, a / b, cf.c_str());
    }
    return 0;
}
