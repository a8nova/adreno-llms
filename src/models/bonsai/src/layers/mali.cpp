// DeviceModel forward pass for Arm Mali: kernels/mali.cl + kernels/q1_gemv_mali.cl.
// One code path for prompts (up to MALI_MB tokens per pass) and replies (1 token).
// Every other GPU uses forward() / prefill() in model.cpp unchanged.
#include "model.h"

#include <cmath>

static const char* env_or(const char* name, const char* dflt) {
    const char* v = getenv(name);
    return v ? v : dflt;
}

bool DeviceModel::mali_init(const std::string& kdir) {
    char name[256] = {0};
    clGetDeviceInfo(ocl_.device(), CL_DEVICE_NAME, sizeof(name), name, nullptr);
    is_mali_ = strstr(name, "Mali") != nullptr;
    const bool want = atoi(env_or("BONSAI_MALI", is_mali_ ? "1" : "0")) != 0;
    if (!want || ES != 4 || m_.head_dim != 128 || m_.heads % m_.kv_heads != 0) return false;
    if (getenv("BONSAI_MALI_FWD") && !atoi(getenv("BONSAI_MALI_FWD"))) return false;   // A/B: generic path
    mali_mb_ = std::max(1, std::min(32, atoi(env_or("BONSAI_MALI_MB", "8"))));
    flush_every_ = atoi(env_or("BONSAI_FLUSH", "1"));
    if (!mali_.init(ocl_.context(), ocl_.device(), ocl_.queue(), kdir, false,
                    std::max({m_.hidden, m_.ffn, m_.heads * m_.head_dim}), mali_mb_)) return false;
    mali_.set_check(false);   // mali_check() below covers every shape, against the CPU
    if (kprof_.on) mali_.on_launch = [this](cl_kernel k) { return kprof_.next(k); };
    const std::string opts = "-DGR=" + std::to_string(m_.heads / m_.kv_heads);
    cl_program p = ocl_.build_program_from_file(kdir + "/mali.cl", opts);
    if (!p) return false;
    bool ok = true;
    auto K = [&](const char* n) {
        cl_int e;
        cl_kernel k = clCreateKernel(p, n, &e);
        if (e != CL_SUCCESS) { fprintf(stderr, "[mali] no kernel %s (%d)\n", n, e); ok = false; }
        return k;
    };
    km_gather_ = K("mali_gather");
    km_rms_ = K("mali_add_rms");
    km_qk_ = K("mali_qk_append");
    km_scores_ = K("mali_scores");
    km_out_ = K("mali_attn_out");
    km_swiglu_ = K("mali_swiglu");
    km_argmax_ = K("mali_argmax");
    return ok;
}

void DeviceModel::mali_scratch() {
    const size_t MB = mali_mb_, F = 4;
    const int maxK = std::max({m_.hidden, m_.ffn, m_.heads * m_.head_dim});
    mx_ = scratch(MB * m_.hidden * F, "m.x");
    mh_ = scratch(MB * m_.hidden * F, "m.h");
    mqkv_ = scratch(MB * (m_.heads + 2 * m_.kv_heads) * m_.head_dim * F, "m.qkv");
    mgu_ = scratch(MB * 2 * m_.ffn * F, "m.gu");
    mscores_ = scratch(MB * m_.heads * CTX_CAP * F, "m.scores");
    mn_ = scratch(MB * maxK * F, "m.n");
    logits_ = scratch((size_t)m_.vocab * F, "logits");
    amax_ = scratch(4, "amax");
    mtok_ = scratch(MB * 4, "m.tok");
    kcache_.assign(m_.layers, nullptr);
    vcache_.assign(m_.layers, nullptr);
    mali_grow_kv(1);
}

// The KV cache starts small and doubles when a chat needs it: Mali backs a buffer with real
// memory as soon as it exists, and most chats never get near the full context.
void DeviceModel::mali_grow_kv(int need) {
    if (need <= kv_rows_) return;
    int rows = kv_rows_ ? kv_rows_ : std::min(512, CTX_CAP);
    while (rows < need) rows *= 2;
    rows = (std::min(rows, CTX_CAP) + 15) & ~15;   // K is stored in blocks of 16 rows
    // [kv head][row][D], fp16: each head's rows are contiguous, which is how the attention reads them.
    const size_t row = (size_t)m_.head_dim * 2, KH = m_.kv_heads;
    cl_command_queue q = ocl_.queue();
    for (auto* cache : {&kcache_, &vcache_})
        for (int L = 0; L < m_.layers; ++L) {
            cl_mem nb = scratch(rows * row * KH, "kv grow");
            if ((*cache)[L]) {
                for (size_t h = 0; h < KH; ++h)   // (the app's OpenCL loader has no clEnqueueCopyBufferRect)
                    CLCHECK(clEnqueueCopyBuffer(q, (*cache)[L], nb, h * kv_rows_ * row, h * rows * row,
                                                kv_rows_ * row, 0, nullptr, nullptr), "kv copy");
                clFinish(q);
                clReleaseMemObject((*cache)[L]);
            }
            (*cache)[L] = nb;
        }
    kv_rows_ = rows;
}

template <typename T>
static int set_arg(cl_kernel k, int i, const T& v, const char* what) {
    CLCHECK(clSetKernelArg(k, i, sizeof(T), &v), what);
    return 0;
}
template <typename... A>
static void set_args(cl_kernel k, const char* what, const A&... a) {
    int i = 0;
    (void)std::initializer_list<int>{set_arg(k, i++, a, what)...};
}

// Tokens [0, M) at positions pos0.. . token < 0 is not supported here (the host always knows it).
void DeviceModel::mali_forward(const int* tokens, int M, int pos0, bool want_logits) {
    if (pos0 + M > CTX_CAP) {
        fprintf(stderr, "FATAL: pos %d >= KV cap %d\n", pos0 + M - 1, CTX_CAP);
        exit(3);
    }
    mali_grow_kv(pos0 + M);
    const int H = m_.hidden, NH = m_.heads, KH = m_.kv_heads, D = m_.head_dim, FF = m_.ffn;
    const int V = m_.vocab, zero = 0, one = 1, smax = CTX_CAP;
    const float eps = m_.rms_eps, scale = 1.0f / sqrtf((float)D);
    cl_command_queue q = ocl_.queue();
    auto run = [&](cl_kernel kk, size_t g, size_t l, const char* what) { run1(kk, g, l, what); };
    auto gemv = [&](QW& W, cl_mem out, int N, int K, const char* what) {
        mali_.set_input(mn_, K, M);
        if (!mali_.gemv(W.bits, W.scales, out, N, K, N, 0, 0, M, nullptr)) {
            fprintf(stderr, "FATAL %s: gemv launch failed\n", what);
            exit(4);
        }
    };
    auto rms = [&](cl_mem add, int has_add, cl_mem w, const char* what) {
        set_args(km_rms_, what, mx_, add, w, mn_, H, eps, has_add);
        run(km_rms_, (size_t)M * 64, 64, what);
    };
    // The token ids must outlive the enqueue: a blocking 4..64 byte write would drain the queue,
    // so they go through a fill per id, which the driver copies at call time.
    for (int m = 0; m < M; ++m)
        CLCHECK(clEnqueueFillBuffer(q, mtok_, &tokens[m], 4, (size_t)m * 4, 4, 0, nullptr, nullptr), "m.tok");
    set_args(km_gather_, "m.gather", tok_embd_.bits, tok_embd_.scales, mx_, mtok_, V, H);
    run2(km_gather_, (size_t)H / 4, M, "m.gather");
    cl_mem add = mh_;
    for (int L = 0; L < m_.layers; ++L) {
        LayerW& w = lw_[L];
        rms(add, L > 0 ? one : zero, w.attn_norm, "m.rms1");
        gemv(w.wqkv, mqkv_, (NH + 2 * KH) * D, H, "m.qkv");
        set_args(km_qk_, "m.qk", mqkv_, w.q_norm, w.k_norm, cos_, sin_, kcache_[L], vcache_[L], NH, KH, eps, pos0, kv_rows_);
        run(km_qk_, (size_t)M * (NH + KH) * 32, 32, "m.qk");
        set_args(km_scores_, "m.scores", mqkv_, kcache_[L], mscores_, NH, KH, pos0, smax, scale, kv_rows_);
        run(km_scores_, (size_t)M * KH * 128, 128, "m.scores");
        set_args(km_out_, "m.out", mscores_, vcache_[L], mn_, NH, KH, pos0, smax, kv_rows_);
        run(km_out_, (size_t)M * KH * 128, 128, "m.out");
        gemv(w.wo, mh_, H, NH * D, "m.wo");
        rms(mh_, one, w.ffn_norm, "m.rms2");
        gemv(w.wgu, mgu_, 2 * FF, H, "m.gu");
        set_args(km_swiglu_, "m.swiglu", mgu_, mn_, FF);
        run2(km_swiglu_, (size_t)FF / 4, M, "m.swiglu");
        gemv(w.wd, mh_, H, FF, "m.wd");
        if (flush_every_ > 0 && (L + 1) % flush_every_ == 0) clFlush(q);
        if (!want_logits && (L + 1) % piece_layers_ == 0 && L + 1 < m_.layers) hand_over_piece();
    }
    if (!want_logits) return;
    rms(mh_, one, out_norm_, "m.rmsf");
    gemv(w_out_, logits_, V, H, "m.logits");
    set_args(km_argmax_, "m.argmax", logits_, amax_, V);
    run1(km_argmax_, 256, 256, "m.argmax");
    clFlush(q);
    if (getenv("BONSAI_TOPK")) print_topk();
}

// Compare the 1-bit GEMV with a CPU sum on this model's own weights: every shape the forward pass
// uses, for one token and for a batch. A GPU or driver that gets one wrong must not be trusted with
// the model; the caller then uses the generic kernels.
bool DeviceModel::mali_check() {
    struct Shape { QW* w; std::vector<std::string> names; };
    std::vector<Shape> shapes = {
        {&lw_[0].wqkv, {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"}},
        {&lw_[0].wo, {"blk.0.attn_output.weight"}},
        {&lw_[0].wgu, {"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"}},
        {&lw_[0].wd, {"blk.0.ffn_down.weight"}},
        {&w_out_, {nnb_.has("output.weight") ? "output.weight" : "token_embd.weight"}}};
    double worst = 0;
    for (Shape& sh : shapes) {
        const int K = (int)nnb_.get(sh.names[0]).ne(0);
        int N = 0;
        for (auto& n : sh.names) N += (int)nnb_.get(n).ne(1);
        const bool head = sh.w == &w_out_;
        for (int M : {1, std::min(mali_mb_, 7)}) {   // 7 = 4 + 2 + 1: all batch widths
            if (M > 1 && head) continue;             // the output head only ever sees one token
            std::vector<float> x((size_t)M * K), y((size_t)M * N, 0.0f), row(K);
            uint32_t r = 12345;
            for (auto& v : x) { r = r * 1664525u + 1013904223u; v = ((int)(r >> 16) - 32768) / 16384.0f; }
            cl_mem out = head ? logits_ : N > m_.ffn ? mgu_ : mqkv_;
            CLCHECK(clEnqueueWriteBuffer(ocl_.queue(), mn_, CL_TRUE, 0, x.size() * 4, x.data(), 0, nullptr, nullptr), "chk.x");
            mali_.set_input(mn_, K, M);
            if (!mali_.gemv(sh.w->bits, sh.w->scales, out, N, K, N, 0, 0, M, nullptr) ||
                clEnqueueReadBuffer(ocl_.queue(), out, CL_TRUE, 0, y.size() * 4, y.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
                fprintf(stderr, "[mali] check: N=%d K=%d M=%d did not run\n", N, K, M);
                return false;
            }
            double se = 0, sr = 0;
            for (int i = 0; i <= 24; ++i) {          // 25 rows, first and last included
                int n = (int)((long)(N - 1) * i / 24), at = n;
                const Tensor* t = nullptr;
                for (auto& nm : sh.names) { t = &nnb_.get(nm); if (n < t->ne(1)) break; n -= (int)t->ne(1); }
                q1_row_decode(t->data, n, K, row.data());
                for (int m = 0; m < M; ++m) {
                    double s = 0;
                    for (int j = 0; j < K; ++j) s += (double)row[j] * x[(size_t)m * K + j];
                    const double d = y[(size_t)m * N + at] - s;
                    se += d * d;
                    sr += s * s;
                }
            }
            const double rel = std::sqrt(se / (sr + 1e-30));
            worst = std::max(worst, rel);
            uint64_t bits;                           // -ffast-math: a plain comparison may miss NaN
            memcpy(&bits, &rel, 8);
            if (((bits >> 52) & 0x7FF) == 0x7FF || rel > 5e-3) {
                fprintf(stderr, "[mali] check: N=%d K=%d M=%d error %.1e\n", N, K, M, rel);
                return false;
            }
        }
    }
    fprintf(stderr, "[mali] all 1-bit kernels match the CPU (worst error %.1e)\n", worst);
    return true;
}
