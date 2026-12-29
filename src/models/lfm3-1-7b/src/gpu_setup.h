// Opens the GPU, picks the dot-product instruction and builds every kernel.
#pragma once
#include "engine.h"

static std::string read_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) DIE("cannot read %s", p.c_str());
    std::string s;
    char b[65536];
    size_t n;
    while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f);
    return s;
}

static std::string dev_str(cl_device_info what) {
    size_t n = 0;
    if (p_clGetDeviceInfo(dev, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::string s(n, 0);
    p_clGetDeviceInfo(dev, what, n, &s[0], nullptr);
    s.resize(strlen(s.c_str()));
    return s;
}

static void gpu_setup(const std::string& kernel_dir) {
    if (!cl_load()) exit(3);
    cl_platform_id plat;
    CK(p_clGetPlatformIDs(1, &plat, nullptr));
    CK(p_clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    cl_int e;
    ctx = p_clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
    CK(e);
    q = p_clCreateCommandQueue(ctx, dev, g_prof ? CL_QUEUE_PROFILING_ENABLE : 0, &e);
    CK(e);
    const std::string ext = dev_str(CL_DEVICE_EXTENSIONS);
    g_dot = ext.find("cl_arm_integer_dot_product_int8") != std::string::npos ? 1
            : ext.find("cl_khr_integer_dot_product") != std::string::npos    ? 2 : 0;
    if (const char* d = getenv("LFM3_DOT")) g_dot = atoi(d);
    fprintf(stderr, "[gpu] %s, dot product %s\n", dev_str(CL_DEVICE_NAME).c_str(), g_dot == 1 ? "arm" : g_dot == 2 ? "khr" : "none");

    g_ops_src = read_file(kernel_dir + "/ops.cl");
    g_q4_src = read_file(kernel_dir + "/q4.cl");
    g_src = g_ops_src;
    cl_program po = build("");
    k_qkrope = kern(po, "qk_norm_rope");
    k_attn = kern(po, "attention");
    k_topk = kern(po, "topk");
    k_sample = kern(po, "sample");
    g_src = g_q4_src;
    char o[32];
    snprintf(o, sizeof o, "-DMISC -DDOT=%d", g_dot);
    cl_program pq = build(o);
    k_quant = kern(pq, "quant_x");
    k_nq = kern(pq, "norm_quant");
    k_sq = kern(pq, "silu_quant");
    k_cq = kern(pq, "conv_quant");
    k_embed = kern(pq, "embed");
}

// Which kernel shape is fastest differs a lot between GPUs (and between driver versions of one GPU), so the first run
// times a few on real weights and the choice is kept in the kernel cache directory. All shapes give the same results.
static void tune(const Weights& w) {
    static const Shape cand[] = {{8, 2, 64}, {4, 2, 64}, {2, 1, 64}, {16, 4, 64}, {64, 4, 64}, {4, 4, 128}};
    const std::string sig = dev_str(CL_DEVICE_NAME) + "|" + dev_str(CL_DRIVER_VERSION) + "|" + std::to_string(fnv(g_q4_src));
    const std::string path = g_cache_dir + "/tune.txt";
    const char* env = getenv("LFM3_TUNE");   // 0: the built-in shapes; 1: time again
    const int mode = env ? atoi(env) : -1;
    bool have = false;
    if (FILE* f = mode != 1 && !g_cache_dir.empty() ? fopen(path.c_str(), "r") : nullptr) {
        char line[512] = {};
        if (fgets(line, sizeof line, f) && std::string(line) == sig + "\n") {
            have = true;
            for (int v = 0; v < NMT; v++) {
                int u;
                have &= fscanf(f, "%d %d %d %d %d %d %d", &SH_Q4[v].lpr, &SH_Q4[v].rpl, &SH_Q4[v].wg, &u, &SH_I8[v].lpr, &SH_I8[v].rpl, &SH_I8[v].wg) == 7;
                g_use_mt[v] = u != 0;
            }
        }
        fclose(f);
    }
    if (!have && mode != 0) {
        const double t0 = now_ms();
        cl_mem X = buf(8 * D * 4), Y = buf((size_t)VOCAB * 4 + 8 * 2 * FF * 4);
        float one = 0.5f;
        CK(p_clEnqueueFillBuffer(q, X, &one, 4, 0, 8 * D * 4, 0, nullptr, nullptr));
        auto time_one = [&](bool i8, const char* wn, int N, Shape sh, int mt, cl_kernel& k) {
            k = build_mm(i8 ? "mm_i8" : "mm_q4", sh, mt);
            size_t kw = 0;
            p_clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof kw, &kw, nullptr);
            if (kw < (size_t)sh.wg) return 1e9;
            quant_x(X, D, mt, D);
            double best = 1e9;
            for (int rep = 0; rep < 3; rep++) {
                CK(p_clFinish(q));
                const double t = now_ms();
                for (int i = 0; i < 5; i++) mm_run(k, sh, w.get(wn), w.get(std::string(wn) + ".s"), Y, D, N, mt, N, 0, "tune");
                CK(p_clFinish(q));
                if (rep) best = std::min(best, (now_ms() - t) / 5 / mt);   // the first pass wakes the GPU up
            }
            return best;
        };
        double per_row = 1e9;   // the fastest smaller row count so far
        for (int v = 0; v < NMT; v++) {
            double best = 1e9;
            for (Shape sh : cand) {
                if (sh.rpl * MTS[v] > 32) continue;
                cl_kernel k;
                const double ms = time_one(false, "L0.w13", 2 * FF, sh, MTS[v], k);
                p_clReleaseKernel(k);
                if (ms < best) { best = ms; SH_Q4[v] = sh; }
            }
            g_use_mt[v] = v == 0 || best < 0.95 * per_row;
            if (g_use_mt[v]) per_row = std::min(per_row, best);
            fprintf(stderr, "[tune] q4 rows=%d lpr=%d rpl=%d wg=%d %.3f ms/row%s\n", MTS[v], SH_Q4[v].lpr, SH_Q4[v].rpl, SH_Q4[v].wg, best, g_use_mt[v] ? "" : " (not used)");
        }
        double best = 1e9;
        for (Shape sh : cand) {
            cl_kernel k;
            const double ms = time_one(true, "embed", VOCAB, sh, 1, k);
            p_clReleaseKernel(k);
            if (ms < best) { best = ms; SH_I8[0] = sh; }
        }
        fprintf(stderr, "[tune] i8 lpr=%d rpl=%d wg=%d %.3f ms, tuning took %.1f s\n", SH_I8[0].lpr, SH_I8[0].rpl, SH_I8[0].wg, best, (now_ms() - t0) / 1e3);
        p_clReleaseMemObject(X);
        p_clReleaseMemObject(Y);
        if (!g_cache_dir.empty()) {
            if (FILE* f = fopen((path + ".tmp").c_str(), "w")) {
                fprintf(f, "%s\n", sig.c_str());
                for (int v = 0; v < NMT; v++)
                    fprintf(f, "%d %d %d %d %d %d %d\n", SH_Q4[v].lpr, SH_Q4[v].rpl, SH_Q4[v].wg, g_use_mt[v] ? 1 : 0, SH_I8[v].lpr, SH_I8[v].rpl, SH_I8[v].wg);
                fclose(f);
                rename((path + ".tmp").c_str(), path.c_str());
            }
        }
    }
    for (int v = 0; v < NMT; v++) {
        k_q4[v] = build_mm("mm_q4", SH_Q4[v], MTS[v]);
        k_i8[v] = build_mm("mm_i8", SH_I8[v], MTS[v]);
    }
}
