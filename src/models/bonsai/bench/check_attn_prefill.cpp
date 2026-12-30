// Checks kernels/attn_prefill.cl against the decode attention (kernels/attention.cl, one token at a
// time, as forward() runs it): the attention output of every prompt token must be the same floats.
// Random q/K/V, Bonsai head shapes. Prints the number of differing floats per case and the timings.
//
//   check_attn_prefill [NH KH D] [pos0,M ...]      default 32 8 128, 0,64 900,64 1500,37 100,1 1535,1
// M=1 cases check the decode form (dec_attn_out) and time one layer of decode attention.
// Env: KDIR=kernels, TT=2.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CK(e, w) do { cl_int e_ = (e); if (e_) { fprintf(stderr, "CL %d at %s\n", e_, w); exit(4); } } while (0)
static cl_context C; static cl_command_queue Q; static cl_device_id D;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static cl_program prog(const std::string& path, const std::string& opts) {
    std::ifstream f(path); if (!f) { fprintf(stderr, "missing %s\n", path.c_str()); exit(2); }
    std::stringstream ss; ss << f.rdbuf(); const std::string src = ss.str(); const char* s = src.c_str();
    cl_int e; cl_program p = clCreateProgramWithSource(C, 1, &s, nullptr, &e); CK(e, "prog");
    if (clBuildProgram(p, 1, &D, opts.c_str(), nullptr, nullptr)) {
        std::vector<char> l(65536, 0); clGetProgramBuildInfo(p, D, CL_PROGRAM_BUILD_LOG, 65535, l.data(), nullptr);
        fprintf(stderr, "build %s failed:\n%s\n", path.c_str(), l.data()); exit(3);
    }
    return p;
}
static cl_mem buf(size_t n, const void* p = nullptr) {
    cl_int e; cl_mem m = clCreateBuffer(C, CL_MEM_READ_WRITE | (p ? CL_MEM_COPY_HOST_PTR : 0), n, (void*)p, &e); CK(e, "buf"); return m;
}
template <class T> static void A(cl_kernel k, int i, const T& v) { CK(clSetKernelArg(k, i, sizeof(T), &v), "arg"); }

int main(int argc, char** argv) {
    int NH = 32, KH = 8, Dh = 128, ai = 1;
    if (argc >= 4 && !strchr(argv[1], ',')) { NH = atoi(argv[1]); KH = atoi(argv[2]); Dh = atoi(argv[3]); ai = 4; }
    std::vector<std::pair<int, int>> cases;
    for (int i = ai; i < argc; ++i) { int a, b; if (sscanf(argv[i], "%d,%d", &a, &b) == 2) cases.push_back({a, b}); }
    if (cases.empty()) cases = {{0, 64}, {900, 64}, {1500, 37}, {100, 1}, {1535, 1}};
    const std::string kd = getenv("KDIR") ? getenv("KDIR") : "kernels";
    const int TT = getenv("TT") ? atoi(getenv("TT")) : 4;   // the engine: 4 for prompt passes, 1 for decode
    cl_platform_id P; cl_int e; CK(clGetPlatformIDs(1, &P, nullptr), "plat");
    CK(clGetDeviceIDs(P, CL_DEVICE_TYPE_GPU, 1, &D, nullptr), "dev");
    C = clCreateContext(nullptr, 1, &D, nullptr, nullptr, &e); CK(e, "ctx");
    Q = clCreateCommandQueue(C, D, 0, &e); CK(e, "q");
    char nm[256] = {0}; clGetDeviceInfo(D, CL_DEVICE_NAME, 255, nm, nullptr); printf("device %s\n", nm);
    cl_program pa = prog(kd + "/attention.cl", "-DMB=8 -cl-fast-relaxed-math");
    cl_program pf = prog(kd + "/attn_prefill.cl", "-DMB=8 -cl-fast-relaxed-math -DNREP=" + std::to_string(NH / KH) + " -DTT=" + std::to_string(TT));
    cl_kernel ks = clCreateKernel(pa, "gqa_attn_scores", &e), ksm = clCreateKernel(pa, "gqa_softmax", &e), ko = clCreateKernel(pa, "gqa_attn_out", &e);
    cl_kernel ps = clCreateKernel(pf, "pf_scores", &e), psm = clCreateKernel(pf, "pf_softmax", &e), po = clCreateKernel(pf, "pf_attn_out", &e);
    cl_kernel pdo = clCreateKernel(pf, "dec_attn_out", &e); CK(e, "dec_attn_out");
    std::mt19937 r(5); std::normal_distribution<float> g(0, 1);
    int bad_total = 0;
    for (auto [pos0, M] : cases) {
        const int S = pos0 + M;
        std::vector<float> q((size_t)M * NH * Dh), kc((size_t)S * KH * Dh), vc((size_t)S * KH * Dh);
        for (auto& v : q) v = g(r); for (auto& v : kc) v = g(r) * 0.3f; for (auto& v : vc) v = g(r);
        cl_mem bq = buf(q.size() * 4, q.data()), bk = buf(kc.size() * 4, kc.data()), bv = buf(vc.size() * 4, vc.data());
        cl_mem sc = buf((size_t)NH * M * S * 4), out = buf((size_t)M * NH * Dh * 4), ref = buf((size_t)NH * Dh * 4), ctr = buf(8);
        const float scale = 1.0f / sqrtf((float)Dh); const int one = 1, rows = NH;
        // reference: one token at a time, decode kernels (q row t, seq_k = pos0 + t + 1)
        std::vector<float> want((size_t)M * NH * Dh);
        const double t0 = now_ms();
        for (int t = 0; t < M; ++t) {
            int c2[2] = {pos0 + t, pos0 + t + 1};
            CK(clEnqueueWriteBuffer(Q, ctr, CL_TRUE, 0, 8, c2, 0, nullptr, nullptr), "ctr");
            cl_buffer_region rg{(size_t)t * NH * Dh * 4, (size_t)NH * Dh * 4};
            cl_mem qt = clCreateSubBuffer(bq, 0, CL_BUFFER_CREATE_TYPE_REGION, &rg, &e); CK(e, "sub");
            A(ks, 0, qt); A(ks, 1, bk); A(ks, 2, sc); A(ks, 3, one); A(ks, 4, ctr); A(ks, 5, NH); A(ks, 6, KH); A(ks, 7, Dh); A(ks, 8, scale);
            size_t g3[3] = {(size_t)NH, 1, (size_t)c2[1]};
            CK(clEnqueueNDRangeKernel(Q, ks, 3, nullptr, g3, nullptr, 0, nullptr, nullptr), "s");
            A(ksm, 0, sc); A(ksm, 1, one); A(ksm, 2, ctr); A(ksm, 3, rows);
            size_t g1 = NH; CK(clEnqueueNDRangeKernel(Q, ksm, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr), "sm");
            A(ko, 0, sc); A(ko, 1, bv); A(ko, 2, ref); A(ko, 3, one); A(ko, 4, ctr); A(ko, 5, NH); A(ko, 6, KH); A(ko, 7, Dh);
            size_t g3o[3] = {(size_t)NH, 1, (size_t)Dh / 4};
            CK(clEnqueueNDRangeKernel(Q, ko, 3, nullptr, g3o, nullptr, 0, nullptr, nullptr), "o");
            CK(clEnqueueReadBuffer(Q, ref, CL_TRUE, 0, (size_t)NH * Dh * 4, &want[(size_t)t * NH * Dh], 0, nullptr, nullptr), "rd");
            clReleaseMemObject(qt);
        }
        const double t1 = now_ms();
        // prompt pass
        const size_t groups = (size_t)KH * ((M + TT - 1) / TT);
        A(ps, 0, bq); A(ps, 1, bk); A(ps, 2, sc); A(ps, 3, pos0); A(ps, 4, M); A(ps, 5, NH); A(ps, 6, KH); A(ps, 7, Dh); A(ps, 8, scale);
        size_t gs[2] = {((size_t)S + 63) / 64 * 64, groups}, ls[2] = {64, 1};
        CK(clEnqueueNDRangeKernel(Q, ps, 2, nullptr, gs, ls, 0, nullptr, nullptr), "ps");
        A(psm, 0, sc); A(psm, 1, S);
        size_t gx = (size_t)NH * M * 64, lx = 64;
        CK(clEnqueueNDRangeKernel(Q, psm, 1, nullptr, &gx, &lx, 0, nullptr, nullptr), "psm");
        if (M == 1) {   // decode: lane per (kv head, d)
            A(pdo, 0, sc); A(pdo, 1, bv); A(pdo, 2, out); A(pdo, 3, S); A(pdo, 4, KH); A(pdo, 5, Dh);
            size_t gd = ((size_t)KH * Dh + 63) / 64 * 64, ld = 64;
            CK(clEnqueueNDRangeKernel(Q, pdo, 1, nullptr, &gd, &ld, 0, nullptr, nullptr), "pdo");
        } else {
        A(po, 0, sc); A(po, 1, bv); A(po, 2, out); A(po, 3, pos0); A(po, 4, M); A(po, 5, NH); A(po, 6, KH); A(po, 7, Dh);
        size_t go[2] = {(size_t)Dh / 4, groups}, lo[2] = {(size_t)Dh / 4, 1};
        CK(clEnqueueNDRangeKernel(Q, po, 2, nullptr, go, lo, 0, nullptr, nullptr), "po");
        }
        std::vector<float> got((size_t)M * NH * Dh);
        CK(clEnqueueReadBuffer(Q, out, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr), "rd2");
        const double t2 = now_ms();
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < got.size(); ++i) if (memcmp(&got[i], &want[i], 4)) { ++bad; mx = std::max(mx, (double)fabsf(got[i] - want[i])); }
        printf("pos0=%d M=%d: %d/%zu floats differ (max %.3g)  token-by-token %.1f ms, pass %.1f ms\n", pos0, M, bad, got.size(), mx, t1 - t0, t2 - t1);
        if (M == 1) {   // decode timing: today's three kernels vs the new three, 30 tokens each, no readback
            int c2[2] = {pos0, pos0 + 1};
            CK(clEnqueueWriteBuffer(Q, ctr, CL_TRUE, 0, 8, c2, 0, nullptr, nullptr), "ctr2");
            size_t g3[3] = {(size_t)NH, 1, (size_t)S}, g1 = NH, g3o[3] = {(size_t)NH, 1, (size_t)Dh / 4};
            A(ks, 0, bq); A(ks, 2, sc); A(ksm, 0, sc); A(ko, 0, sc); A(ko, 2, ref);
            clFinish(Q); double a0 = now_ms();
            for (int i = 0; i < 30; ++i) {
                CK(clEnqueueNDRangeKernel(Q, ks, 3, nullptr, g3, nullptr, 0, nullptr, nullptr), "s");
                CK(clEnqueueNDRangeKernel(Q, ksm, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr), "sm");
                CK(clEnqueueNDRangeKernel(Q, ko, 3, nullptr, g3o, nullptr, 0, nullptr, nullptr), "o");
            }
            clFinish(Q); double a1 = now_ms();
            size_t gd = ((size_t)KH * Dh + 63) / 64 * 64, ld = 64;
            for (int i = 0; i < 30; ++i) {
                CK(clEnqueueNDRangeKernel(Q, ps, 2, nullptr, gs, ls, 0, nullptr, nullptr), "ps");
                CK(clEnqueueNDRangeKernel(Q, psm, 1, nullptr, &gx, &lx, 0, nullptr, nullptr), "psm");
                CK(clEnqueueNDRangeKernel(Q, pdo, 1, nullptr, &gd, &ld, 0, nullptr, nullptr), "pdo");
            }
            clFinish(Q); double a2 = now_ms();
            printf("  decode attention at %d keys, one layer: today %.3f ms, new %.3f ms (%.1fx)\n", S, (a1 - a0) / 30, (a2 - a1) / 30, (a1 - a0) / (a2 - a1));
        }
        bad_total += bad;
        for (cl_mem m : {bq, bk, bv, sc, out, ref, ctr}) clReleaseMemObject(m);
    }
    printf(bad_total ? "ATTN_PREFILL MISMATCH\n" : "ATTN_PREFILL EXACT\n");
    return bad_total ? 1 : 0;
}
