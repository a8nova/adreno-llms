// LFM3-1.7B (Q4_0) on the GPU: OpenCL state, weights, and one forward pass. Every numeric step is a kernel in
// kernels/ops.cl or kernels/q4.cl. Structure from nnopt's fp16 port (nnopt-dev/LFM3-1.7B-DFlash2-OpenCL); the Q4
// matrix products, loader and cache are this repo's.
#pragma once
#include "cl_loader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static double now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
#define DIE(...)                          \
    do {                                  \
        fprintf(stderr, "error: " __VA_ARGS__); \
        fprintf(stderr, "\n");            \
        exit(2);                          \
    } while (0)

// ---------------------------------------------------------------- config (the GGUF's metadata; convert_weights.py checks it)
static const int D = 2048, NL = 24, NQ = 16, NKV = 4, HD = 128, FF = 7680, VOCAB = 128000;
static const int QKVG = NQ * HD + 2 * NKV * HD + NQ;  // 3088
static const float EPS = 1e-5f;
static const int SWA = 256;
static const int EOS = 124900;
static const int MAXM = 16;      // tokens per forward chunk while reading a prompt
static const int MAXPOS = 4096;  // KV cache length (ops.cl MAXCTX)
// layer_types: 0 conv, 1 full_attention, 2 sliding_attention
static const int LT[NL] = {0, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0};

// ---------------------------------------------------------------- OpenCL state
static cl_context ctx;
static cl_command_queue q;
static cl_device_id dev;
static bool g_prof = false;
struct ProfRow { double ms = 0; int count = 0; long m = 0, n = 0, k = 0; std::string phase; };
static std::map<std::string, ProfRow> g_profrows;
static std::string g_phase = "prefill";
struct PendingEv { cl_event ev; std::string key; long m, n, k; };
static std::vector<PendingEv> g_pending;

static void prof_collect() {
    if (!g_prof) return;
    for (auto& p : g_pending) {
        cl_ulong a = 0, b = 0;
        p_clGetEventProfilingInfo(p.ev, CL_PROFILING_COMMAND_START, sizeof a, &a, nullptr);
        p_clGetEventProfilingInfo(p.ev, CL_PROFILING_COMMAND_END, sizeof b, &b, nullptr);
        auto& r = g_profrows[p.key];
        r.ms += (b - a) / 1e6;
        r.count++;
        r.m = p.m; r.n = p.n; r.k = p.k;
        p_clReleaseEvent(p.ev);
    }
    g_pending.clear();
}

static void launch(cl_kernel k, int dims, const size_t* gws, const size_t* lws, const char* name, long m = 0,
                   long n = 0, long kk = 0) {
    cl_event ev = nullptr;
    CK(p_clEnqueueNDRangeKernel(q, k, dims, nullptr, gws, lws, 0, nullptr, g_prof ? &ev : nullptr));
    if (g_prof) {
        char key[256];
        snprintf(key, sizeof key, "%s|%s|%ld|%ld|%ld", g_phase.c_str(), name, m, n, kk);
        g_pending.push_back({ev, key, m, n, kk});
        if (g_pending.size() > 4000) {
            CK(p_clFinish(q));
            prof_collect();
        }
    }
}

template <typename T>
static void arg(cl_kernel k, int i, const T& v) { CK(p_clSetKernelArg(k, i, sizeof(T), &v)); }

// Hands the GPU over in pieces so the phone's screen can draw in between. Only with NNOPT_GPU_YIELD=1, which the Edgi
// app sets. At most two pieces of 25 ms are queued: the screen waits no longer than for one drained piece of 50 ms
// (gpu_pacer.h in the other engines), and the GPU has the next piece ready when one ends.
struct Pacer {
    bool on = getenv("NNOPT_GPU_YIELD") && atoi(getenv("NNOPT_GPU_YIELD"));
    double budget = (getenv("NNOPT_GPU_YIELD_MS") ? atof(getenv("NNOPT_GPU_YIELD_MS")) : 50) / 2, last = 0, ms_per_row = 0.5;
    double queued = 0, before = 0;   // rows (layer x token) in the piece being queued, and in the one before it
    cl_event prev = nullptr;
    void begin() {
        if (prev) p_clReleaseEvent(prev);
        prev = nullptr;
        last = now_ms();
        queued = before = 0;
    }
    void layer(int rows) {
        if (!on) return;
        queued += rows;
        if (queued * ms_per_row < budget) return;
        cl_event ev;
        CK(p_clEnqueueMarkerWithWaitList(q, 0, nullptr, &ev));
        CK(p_clFlush(q));
        if (prev) {
            CK(p_clWaitForEvents(1, &prev));
            p_clReleaseEvent(prev);
            const double t = now_ms(), per = (t - last) / before;   // the GPU ran `before` rows since the last wait
            ms_per_row = 0.7 * ms_per_row + 0.3 * std::min(std::max(per, 0.005), 100.0);
            last = t;
        }
        prev = ev;
        before = queued;
        queued = 0;
    }
};
static Pacer g_pacer;

static cl_mem buf(size_t bytes, const void* host = nullptr) {
    cl_int e;
    cl_mem m = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0), bytes, (void*)host, &e);
    if (e != CL_SUCCESS) DIE("clCreateBuffer(%zu) failed: %d", bytes, e);
    return m;
}

static uint64_t fnv(const std::string& s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

static std::string g_cache_dir;
static std::string g_src;
static std::string g_std;   // "-cl-std=CL3.0 " where the dot product needs it

static cl_program build(const std::string& own) {
    const std::string opts = g_std + own;
    char name[256] = {}, drv[256] = {};
    p_clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr);
    p_clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof drv, drv, nullptr);
    uint64_t h = fnv(g_src + "|" + opts + "|" + name + "|" + drv);
    char path[1024];
    snprintf(path, sizeof path, "%s/prog_%016llx.bin", g_cache_dir.c_str(), (unsigned long long)h);
    cl_int e;
    cl_program p = nullptr;
    if (!g_cache_dir.empty()) {
        FILE* f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            size_t sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            std::vector<unsigned char> bin(sz);
            if (fread(bin.data(), 1, sz, f) == sz) {
                const unsigned char* bp = bin.data();
                cl_int st;
                p = p_clCreateProgramWithBinary(ctx, 1, &dev, &sz, &bp, &st, &e);
                if (e != CL_SUCCESS || st != CL_SUCCESS || p_clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr) != CL_SUCCESS) {
                    if (p) p_clReleaseProgram(p);
                    p = nullptr;
                }
            }
            fclose(f);
        }
    }
    if (p) return p;
    const char* s = g_src.c_str();
    p = p_clCreateProgramWithSource(ctx, 1, &s, nullptr, &e);
    CK(e);
    e = p_clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr);
    if (e != CL_SUCCESS) {
        size_t n = 0;
        p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, 0);
        p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
        DIE("clBuildProgram(%s) failed %d:\n%s", opts.c_str(), e, log.c_str());
    }
    if (!g_cache_dir.empty()) {
        size_t sz = 0;
        p_clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof sz, &sz, nullptr);
        std::vector<unsigned char> bin(sz);
        unsigned char* bp = bin.data();
        p_clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr);
        std::string tmp = std::string(path) + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (f) {
            const bool ok = fwrite(bin.data(), 1, sz, f) == sz;
            if (fclose(f) == 0 && ok) rename(tmp.c_str(), path);
            else unlink(tmp.c_str());   // no room: build it again next time
        }
    }
    return p;
}

static cl_kernel kern(cl_program p, const char* name) {
    cl_int e;
    cl_kernel k = p_clCreateKernel(p, name, &e);
    if (e != CL_SUCCESS) DIE("clCreateKernel(%s) failed %d", name, e);
    return k;
}

// ---------------------------------------------------------------- weights
struct Weights {
    std::map<std::string, cl_mem> t;
    cl_mem (*reorder)(const std::string& name, cl_mem m, size_t bytes) = nullptr;
    cl_mem get(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) DIE("missing weight %s", n.c_str());
        return it->second;
    }
};

static void load_blob(const std::string& dir, const std::string& stem, Weights& w, size_t& total) {
    std::string idx = dir + "/" + stem + ".idx", bin = dir + "/" + stem + ".bin";
    FILE* f = fopen(idx.c_str(), "r");
    if (!f) DIE("cannot open %s", idx.c_str());
    int fd = open(bin.c_str(), O_RDONLY);
    if (fd < 0) DIE("cannot open %s", bin.c_str());
    struct stat st;
    fstat(fd, &st);
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        char name[256], dt[8];
        unsigned long long off, nb;
        if (sscanf(line, "%255s %7s %llu %llu", name, dt, &off, &nb) != 4) continue;
        if (off + nb > (unsigned long long)st.st_size) DIE("%s: tensor %s beyond the file", bin.c_str(), name);
        // map only this tensor (page-aligned window), copy it to the GPU, unmap: no full heap copy of the weights
        size_t pg = off & ~(size_t)(sysconf(_SC_PAGESIZE) - 1), len = off + nb - pg;   // 4 KB or 16 KB pages
        void* m = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, pg);
        if (m == MAP_FAILED) DIE("mmap %s failed", name);
        w.t[name] = buf(nb, (char*)m + (off - pg));
        munmap(m, len);
        if (w.reorder) w.t[name] = w.reorder(name, w.t[name], nb);
        total += nb;
    }
    fclose(f);
    close(fd);
}

// ---------------------------------------------------------------- matrix products
struct Shape { int lpr, rpl, wg; };                  // q4.cl: lanes per row group, rows per lane group, work-group size
static const int NMT = 4;
static const int MTS[NMT] = {1, 2, 4, 8};            // rows of X per call; more rows run as several calls
static Shape SH_Q4[NMT] = {{8, 2, 64}, {8, 2, 64}, {8, 2, 64}, {4, 2, 64}};
static Shape SH_I8[NMT] = {{16, 4, 64}, {8, 2, 64}, {8, 2, 64}, {4, 2, 64}};
static bool g_use_mt[NMT] = {true, true, true, true};  // tune(): row counts worth using on this GPU
static cl_kernel k_q4[NMT], k_i8[NMT], k_quant, k_nq, k_sq, k_cq, k_embed, k_qkrope, k_attn, k_topk, k_sample;
static cl_mem g_xq, g_xs;                            // int8 activations of the current product
static int g_dot = 0;
static bool g_rows = false;                          // Adreno: one lane per row, weights stored [KB][N] (q4.cl)
static std::string g_ops_src, g_q4_src;

static cl_kernel build_mm(bool i8, Shape s, int mt) {
    char o[160];
    if (g_rows) {
        snprintf(o, sizeof o, "-DDOT=%d -DRMT=%d", g_dot, mt);
        g_src = g_q4_src;
        return kern(build(o), i8 ? "row_i8" : "row_q4");
    }
    snprintf(o, sizeof o, "-DDOT=%d -DMT=%d -DLPR=%d -DRPL=%d -DWG=%d", g_dot, mt, s.lpr, s.rpl, s.wg);
    g_src = g_q4_src;
    return kern(build(o), i8 ? "mm_i8" : "mm_q4");
}

// int8 activations of M rows of X, for the products that follow with the same X
static void quant_x(cl_mem X, int K, int M, int ldx) {
    int KB = K / 32;
    arg(k_quant, 0, X); arg(k_quant, 1, ldx); arg(k_quant, 2, KB); arg(k_quant, 3, g_xq); arg(k_quant, 4, g_xs);
    size_t g[2] = {(size_t)KB, (size_t)M};
    launch(k_quant, 2, g, nullptr, "quant x", M, K, 0);
}

static void mm_run(cl_kernel k, Shape s, cl_mem W, cl_mem Sc, cl_mem Y, int K, int N, int mt, int ldy, int m0,
                   const char* name) {
    if (g_rows) {
        const int KB = K / 32, xoff = m0 * KB, yoff = m0 * ldy;
        arg(k, 0, W); arg(k, 1, Sc); arg(k, 2, g_xq); arg(k, 3, g_xs); arg(k, 4, Y); arg(k, 5, KB); arg(k, 6, N);
        arg(k, 7, ldy); arg(k, 8, xoff); arg(k, 9, yoff);
        const size_t g = (size_t)(N + 63) / 64 * 64, l = 64;
        launch(k, 1, &g, &l, name, mt, N, K);
        return;
    }
    int KB = K / 32, per = s.wg / s.lpr * s.rpl, groups = (N + per - 1) / per;
    int gx = std::min(groups, 4096), gy = (groups + gx - 1) / gx, xoff = m0 * KB, yoff = m0 * ldy;
    arg(k, 0, W); arg(k, 1, Sc); arg(k, 2, g_xq); arg(k, 3, g_xs); arg(k, 4, Y); arg(k, 5, KB); arg(k, 6, N);
    arg(k, 7, ldy); arg(k, 8, gx); arg(k, 9, xoff); arg(k, 10, yoff);
    size_t g[2] = {(size_t)gx * s.wg, (size_t)gy}, l[2] = {(size_t)s.wg, 1};
    launch(k, 2, g, l, name, mt, N, K);
}

// Y[m, :] = W X[m, :] for M rows; X is already in g_xq / g_xs (one of the *_quant kernels put it there)
static void mm(const Weights& w, const char* wn, bool i8, cl_mem Y, int K, int N, int M, int ldy, const char* name) {
    cl_mem W = w.get(wn), Sc = w.get(std::string(wn) + ".s");
    for (int m = 0; m < M;) {
        int v = NMT - 1;
        while (MTS[v] > M - m || (v && !g_use_mt[v])) v--;
        mm_run(i8 ? k_i8[v] : k_q4[v], i8 ? SH_I8[v] : SH_Q4[v], W, Sc, Y, K, N, MTS[v], ldy, m, name);
        m += MTS[v];
    }
}

static void topk(cl_mem L, int rows, int N, int ldl, int K, cl_mem ids, cl_mem vals, int ldo) {
    cl_kernel k = k_topk;
    arg(k, 0, L); arg(k, 1, N); arg(k, 2, ldl); arg(k, 3, K); arg(k, 4, ids); arg(k, 5, vals); arg(k, 6, ldo);
    size_t g = (size_t)rows * 256, l = 256;
    launch(k, 1, &g, &l, K == 1 ? "argmax" : "topk", rows, N, K);
}

struct Target {
    Weights w;
    cl_mem x, big, att, o, logits, tok, ids, vals;
    cl_mem kc[NL], vc[NL], ring[NL];

    void alloc() {
        size_t f = sizeof(float);
        g_xq = buf((size_t)MAXM * FF);
        g_xs = buf((size_t)MAXM * FF / 32 * 8);
        x = buf(MAXM * D * f);
        big = buf(MAXM * 2 * FF * f);
        att = buf(MAXM * D * f);
        o = buf(MAXM * D * f);
        logits = buf((size_t)MAXM * VOCAB * f);
        tok = buf(64 * sizeof(int));
        ids = buf(MAXM * 32 * sizeof(int));
        vals = buf(MAXM * 32 * f);
        for (int i = 0; i < NL; i++) {
            kc[i] = vc[i] = ring[i] = nullptr;
            if (LT[i] == 0) {
                ring[i] = buf(32 * D * f);
                float z = 0;
                CK(p_clEnqueueFillBuffer(q, ring[i], &z, sizeof z, 0, 32 * D * f, 0, nullptr, nullptr));
            } else {
                kc[i] = buf((size_t)NKV * MAXPOS * HD * f);
                vc[i] = buf((size_t)NKV * MAXPOS * HD * f);
            }
        }
    }

    // Residual update with the last product (or none), then the next product's normalized int8 input
    void norm_quant(cl_mem post, cl_mem pre, int rows, int rrow, int add) {
        cl_kernel k = k_nq;
        float eps = EPS;
        arg(k, 0, o); arg(k, 1, post); arg(k, 2, x); arg(k, 3, pre); arg(k, 4, g_xq); arg(k, 5, g_xs); arg(k, 6, add);
        arg(k, 7, rrow); arg(k, 8, eps);
        size_t gs = (size_t)rows * 64, ls = 64;
        launch(k, 1, &gs, &ls, "norms + quant", rows, D, 0);
    }

    // One causal forward of M (<= MAXM) tokens at positions p0..p0+M-1, token ids from `tokbuf`.
    // Logits (fp32) for rows [lrow, M) land in logits[0 .. M-lrow) when lrow < M.
    void forward(cl_mem tokbuf, int M, int p0, int lrow) {
        if (p0 + M > MAXPOS) DIE("more than %d tokens", MAXPOS);
        {
            cl_kernel k = k_embed;
            int d = D;
            arg(k, 0, w.get("embed")); arg(k, 1, w.get("embed.s")); arg(k, 2, tokbuf); arg(k, 3, x); arg(k, 4, d);
            size_t gs[2] = {(size_t)D, (size_t)M}, ls[2] = {64, 1};
            launch(k, 2, gs, ls, "embed", M, D, 0);
        }
        char nm[64];
        // modeling_lfm3.py:472-500: h = x + post_operator_norm(op(operator_norm(x)));
        //                           out = h + post_ffn_norm(mlp(ffn_norm(h)))
        for (int i = 0; i < NL; i++) {
            auto Wl = [&](int l, const char* s) { snprintf(nm, sizeof nm, "L%d.%s", l, s); return w.get(nm); };
            auto W = [&](const char* s) { return Wl(i, s); };
            auto P = [&](const char* s, cl_mem Y, int K, int N, const char* label) {
                snprintf(nm, sizeof nm, "L%d.%s", i, s);
                mm(w, nm, false, Y, K, N, M, N, label);
            };
            norm_quant(Wl(i ? i - 1 : 0, "post_ffn_norm"), W("operator_norm"), M, 0, i > 0);
            if (LT[i] == 0) {
                P("in_proj", big, D, 3 * D, "conv in_proj");
                cl_kernel k = k_cq;
                arg(k, 0, big); arg(k, 1, ring[i]); arg(k, 2, W("conv_w")); arg(k, 3, p0); arg(k, 4, g_xq); arg(k, 5, g_xs);
                size_t gs[2] = {(size_t)D / 32, (size_t)M};
                launch(k, 2, gs, nullptr, "conv + quant", M, D, 7);
                P("out_proj", o, D, D, "conv out_proj");
            } else {
                P("qkvg", big, D, QKVG, "qkvg proj");
                bool full = LT[i] == 1;
                int ang = full ? 32 : 64;  // partial_rotary_factor 0.5 on full attention
                float theta = full ? 1e6f : 1e4f, eps = EPS;
                int ld = QKVG, nq = NQ, nkv = NKV, mp = MAXPOS;
                cl_kernel k = k_qkrope;
                arg(k, 0, big); arg(k, 1, ld); arg(k, 2, W("q_norm")); arg(k, 3, W("k_norm")); arg(k, 4, nq);
                arg(k, 5, nkv); arg(k, 6, p0); arg(k, 7, ang); arg(k, 8, theta); arg(k, 9, eps); arg(k, 10, kc[i]);
                arg(k, 11, vc[i]); arg(k, 12, mp); arg(k, 13, 0);
                size_t gs[2] = {(size_t)(NQ + NKV) * 64, (size_t)M}, ls[2] = {64, 1};
                launch(k, 2, gs, ls, "qk norm rope", M, NQ + NKV, 0);
                k = k_attn;
                int goff = NQ * HD + 2 * NKV * HD, ldo = D, win = full ? 0 : SWA;
                arg(k, 0, big); arg(k, 1, ld); arg(k, 2, nq); arg(k, 3, nkv); arg(k, 4, goff); arg(k, 5, kc[i]);
                arg(k, 6, vc[i]); arg(k, 7, mp); arg(k, 8, att); arg(k, 9, ldo); arg(k, 10, p0); arg(k, 11, win); arg(k, 12, 0);
                size_t ga[2] = {(size_t)NQ * 64, (size_t)M};
                launch(k, 2, ga, ls, "attention", M, NQ, 0);
                quant_x(att, D, M, D);
                P("o_proj", o, D, D, "o_proj");
            }
            norm_quant(W("post_operator_norm"), W("ffn_norm"), M, 0, 1);
            P("w13", big, D, 2 * FF, "mlp w1+w3");
            {
                cl_kernel k = k_sq;
                int kb = FF / 32;
                arg(k, 0, big); arg(k, 1, kb); arg(k, 2, g_xq); arg(k, 3, g_xs);
                size_t gs[2] = {(size_t)kb, (size_t)M};
                launch(k, 2, gs, nullptr, "silu + quant", M, FF, 0);
            }
            P("w2", o, FF, D, "mlp w2");
            if ((i & 3) == 3) CK(p_clFlush(q));   // let the GPU start while the rest is being queued
            g_pacer.layer(M);
        }
        if (lrow < M) {
            // only the rows whose logits are wanted: move their last product to the front of `o`
            const int r = M - lrow;
            if (lrow > 0)
                CK(p_clEnqueueCopyBuffer(q, o, att, (size_t)lrow * D * 4, 0, (size_t)r * D * 4, 0, nullptr, nullptr));
            if (lrow > 0) std::swap(o, att);
            snprintf(nm, sizeof nm, "L%d.post_ffn_norm", NL - 1);
            norm_quant(w.get(nm), w.get("final_norm"), r, lrow, 1);
            if (lrow > 0) std::swap(o, att);
            mm(w, "embed", true, logits, D, VOCAB, r, VOCAB, "lm_head");
        }
    }
};
