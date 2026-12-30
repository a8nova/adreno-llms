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

// Adreno: a tensor of the file, [rows][blocks], in the order the row_* kernels read, [blocks][rows].
static cl_mem reorder(const std::string& name, cl_mem m, size_t bytes) {
    const std::string base = name.substr(0, name.size() - (name.size() > 2 && name.compare(name.size() - 2, 2, ".s") == 0 ? 2 : 0));
    const std::string part = base.substr(base.find('.') + 1);
    const bool scale = base != name, i8 = base == "embed";
    if (!i8 && part != "in_proj" && part != "out_proj" && part != "qkvg" && part != "o_proj" && part != "w13" && part != "w2") return m;
    const int bw = (scale ? 2 : 16) * (i8 ? 2 : 1), KB = (part == "w2" ? FF : D) / 32;
    static std::map<int, cl_kernel> ks;
    if (!ks[bw]) {
        g_src = g_q4_src;
        ks[bw] = kern(build("-DDOT=0 -DBW=" + std::to_string(bw)), "tr_blocks");
    }
    cl_mem out = buf(bytes);
    arg(ks[bw], 0, m); arg(ks[bw], 1, out); arg(ks[bw], 2, KB);
    size_t g[2] = {bytes / bw / KB, (size_t)KB};
    launch(ks[bw], 2, g, nullptr, "reorder");
    CK(p_clFinish(q));   // so that only one tensor at a time is in memory twice
    p_clReleaseMemObject(m);
    return out;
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
    g_rows = dev_str(CL_DEVICE_NAME).find("Adreno") != std::string::npos;
    if (const char* d = getenv("LFM3_ROWS")) g_rows = atoi(d) != 0;
    if (g_rows && g_dot == 2) {   // the packed functions, which this driver only offers to OpenCL C 3.0
        g_dot = 3;
        g_std = "-cl-std=CL3.0 ";
    }
    if (const char* d = getenv("LFM3_DOT")) g_dot = atoi(d);
    fprintf(stderr, "[gpu] %s, %s, dot product %s\n", dev_str(CL_DEVICE_NAME).c_str(), g_rows ? "a lane per row" : "lanes share rows", g_dot == 1 ? "arm" : g_dot == 2 ? "khr" : g_dot == 3 ? "khr packed" : "none");

    g_ops_src = read_file(kernel_dir + "/ops.cl");
    g_q4_src = read_file(kernel_dir + "/q4.cl");
    g_src = g_ops_src;
    cl_program po = build("");
    k_qkrope = kern(po, "qk_norm_rope");
    k_attn = kern(po, "attention");
    k_topk = kern(po, "topk");
    k_sample = kern(po, "sample");
    g_src = g_q4_src;
    char o[80];
    snprintf(o, sizeof o, "-DMISC -DDOT=%d -DTR=%d -DVOCAB=%d", g_dot, g_rows ? 1 : 0, VOCAB);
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
    std::vector<Shape> cand = {{8, 2, 64}, {4, 2, 64}, {2, 1, 64}, {16, 4, 64}, {64, 4, 64}, {4, 4, 128}};
    if (g_rows) cand = {{1, 1, 64}};   // one shape; only the row counts are compared
    const std::string sig = dev_str(CL_DEVICE_NAME) + "|" + dev_str(CL_DRIVER_VERSION) + "|" + std::to_string(fnv(g_q4_src)) + (g_rows ? "|rows" : "");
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
        // Best time per row of each candidate. The GPU raises its clock only under load, so it is kept busy first and
        // the candidates take turns: a slow moment then hits all of them, not one.
        auto pick = [&](bool i8, const char* wn, int N, int mt, Shape& out) {
            const int NC = (int)cand.size(), reps = 8;
            std::vector<cl_kernel> k(NC);
            std::vector<double> ms(NC);
            for (int c = 0; c < NC; c++) {
                ms[c] = 1e9;
                if (cand[c].rpl * mt > 32) continue;
                k[c] = build_mm(i8, cand[c], mt);
                size_t kw = 0;
                p_clGetKernelWorkGroupInfo(k[c], dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof kw, &kw, nullptr);
                if (kw < (size_t)cand[c].wg) { p_clReleaseKernel(k[c]); k[c] = nullptr; }
            }
            quant_x(X, D, mt, D);
            cl_mem W = w.get(wn), Sc = w.get(std::string(wn) + ".s");
            for (int round = 0; round < 4; round++)   // round 0 only warms the GPU up
                for (int c = 0; c < NC; c++) {
                    if (!k[c]) continue;
                    CK(p_clFinish(q));
                    const double t = now_ms();
                    const int n = i8 ? 2 : reps;
                    for (int i = 0; i < n; i++) mm_run(k[c], cand[c], W, Sc, Y, D, N, mt, N, 0, "tune");
                    CK(p_clFinish(q));
                    if (round) ms[c] = std::min(ms[c], (now_ms() - t) / n / mt);
                }
            int best = 0;   // cand[0] is the one that is good on most GPUs: another has to be clearly faster
            for (int c = 1; c < NC; c++) if (ms[c] < 0.95 * ms[best]) best = c;
            for (cl_kernel x : k) if (x) p_clReleaseKernel(x);
            out = cand[best];
            return ms[best];
        };
        double per_row = 1e9;   // the fastest smaller row count so far
        for (int v = 0; v < NMT; v++) {
            const double best = pick(false, "L0.w13", 2 * FF, MTS[v], SH_Q4[v]);
            g_use_mt[v] = v == 0 || best < 0.95 * per_row;
            if (g_use_mt[v]) per_row = std::min(per_row, best);
            fprintf(stderr, "[tune] q4 rows=%d lpr=%d rpl=%d wg=%d %.3f ms/row%s\n", MTS[v], SH_Q4[v].lpr, SH_Q4[v].rpl, SH_Q4[v].wg, best, g_use_mt[v] ? "" : " (not used)");
        }
        const double best = pick(true, "embed", VOCAB, 1, SH_I8[0]);
        fprintf(stderr, "[tune] i8 lpr=%d rpl=%d wg=%d %.3f ms, tuning took %.1f s\n", SH_I8[0].lpr, SH_I8[0].rpl, SH_I8[0].wg, best, (now_ms() - t0) / 1e3);
        p_clReleaseMemObject(X);
        p_clReleaseMemObject(Y);
        if (!g_cache_dir.empty()) {
            if (FILE* f = fopen((path + ".tmp").c_str(), "w")) {
                fprintf(f, "%s\n", sig.c_str());
                for (int v = 0; v < NMT; v++)
                    fprintf(f, "%d %d %d %d %d %d %d\n", SH_Q4[v].lpr, SH_Q4[v].rpl, SH_Q4[v].wg, g_use_mt[v] ? 1 : 0, SH_I8[v].lpr, SH_I8[v].rpl, SH_I8[v].wg);
                const bool ok = !ferror(f);
                if (fclose(f) == 0 && ok) rename((path + ".tmp").c_str(), path.c_str());
                else unlink((path + ".tmp").c_str());
            }
        }
    }
    for (int v = 0; v < NMT; v++) {
        k_q4[v] = build_mm(false, SH_Q4[v], MTS[v]);
        k_i8[v] = build_mm(true, SH_I8[v], MTS[v]);
    }
}
