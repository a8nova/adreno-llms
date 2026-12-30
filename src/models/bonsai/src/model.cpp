// OpenCL device model — driver + setup (constructor, forward/prefill loops,
// program build, weight upload, scratch + rope-table allocation). The per-op
// kernel dispatch helpers live in layers/{attention,mlp,embedding,layer_norm}.cpp.
#include "model.h"

#include <chrono>
#include <atomic>

// Architectures this runtime has kernels for. The forward pass below is a
// uniform dense decoder: fused QKV, QK-norm, GQA over a per-token KV cache,
// full RoPE, SwiGLU MLP. A hybrid stack ("qwen35" — 3 Gated-DeltaNet linear
// blocks per gated-attention block, partial mRoPE, recurrent state instead of
// a KV cache) shares only the Q1 GEMV kernels. Converting such a model is
// allowed (see scripts/convert_to_nnb.py) so its layout can be developed
// against, but executing it here would silently produce garbage — so refuse.
static bool arch_has_kernels(const std::string& arch) {
    return arch.empty() || arch == "qwen3";
}

DeviceModel::DeviceModel(const Nnb& nnb, OpenCLContext& ocl, const std::string& kdir)
    : nnb_(nnb), m_(nnb.meta), ocl_(ocl) {
    if (!arch_has_kernels(m_.arch)) {
        fprintf(stderr,
                "FATAL: no device kernels for architecture '%s'.\n"
                "  This runtime implements a uniform dense decoder (qwen3).\n",
                m_.arch.c_str());
        if (!m_.layer_types.empty()) {
            const size_t nl = std::count(m_.layer_types.begin(),
                                         m_.layer_types.end(), 'L');
            fprintf(stderr,
                    "  This model is hybrid: %zu of %d blocks are Gated-DeltaNet\n"
                    "  linear attention, which needs a recurrent-state operator\n"
                    "  (conv1d window + delta-rule scan), gated attention, and a\n"
                    "  per-layer-kind forward loop. None of those exist yet.\n",
                    nl, m_.layers);
        }
        exit(5);
    }
    const auto t0 = std::chrono::steady_clock::now();
    mali_fwd_ = mali_init(kdir);
    if (!mali_fwd_) build_programs(kdir);
    const auto t1 = std::chrono::steady_clock::now();
    upload_weights();
    const auto t2 = std::chrono::steady_clock::now();
    auto ms = [](auto d) { return (int)std::chrono::duration_cast<std::chrono::milliseconds>(d).count(); };
    fprintf(stderr, "[load] kernels %d ms, weights %d ms\n", ms(t1 - t0), ms(t2 - t1));
    choose_context();
    make_rope_tables();
    if (mali_fwd_) {
        mali_scratch();
        if (!mali_check()) {
            fprintf(stderr, "[mali] falling back to the generic kernels\n");
            mali_fwd_ = false;
            mali_.set_check(true);   // the generic path compares with its own kernels on first use
            build_programs(kdir);
            for (auto* c : {&kcache_, &vcache_}) { for (cl_mem m : *c) clReleaseMemObject(m); c->clear(); }
        }
    }
    if (!mali_fwd_) make_scratch();
    ctr_.resize((size_t)CTX_CAP + 1);
    for (int i = 0; i <= CTX_CAP; ++i) ctr_[i] = i;
    prof_.on = getenv("BONSAI_PROF") != nullptr;
    prof_.q = ocl_.queue();
    attn2_.init(ocl_.context(), ocl_.device(), ES, m_.heads, m_.head_dim, CTX_CAP);
    hybrid_ = getenv("BONSAI_HYBRID") != nullptr && ES == 4;  // fp32 out only
    hybrid_readonly_ = getenv("BONSAI_HYBRID_READONLY") != nullptr;
    if (const char* f = getenv("BONSAI_HYBRID_FRAC")) hybrid_frac_ = atof(f);
    if (const char* t = getenv("BONSAI_HYBRID_THREADS")) hybrid_threads_ = atoi(t);
    if (hybrid_) {
        const int maxK = std::max(m_.hidden, m_.ffn);
        hx_.resize(maxK);
        hout_.resize((size_t)(2 * m_.ffn * hybrid_frac_) + 256);
        fprintf(stderr, "[hybrid] CPU+GPU on: frac=%.2f threads=%d\n",
                hybrid_frac_, hybrid_threads_);
    } else if (!mali_fwd_ && !no_xsum_ && !use_img_) {
        mali_.init(ocl_.context(), ocl_.device(), ocl_.queue(), kdir, ES == 2,
                   std::max({m_.hidden, m_.ffn, m_.heads * m_.head_dim}), M_MAX);
        if (kprof_.on) mali_.on_launch = [this](cl_kernel k) { return kprof_.next(k); };
    }
}

DeviceModel::~DeviceModel() { prof_.dump(); }

// Grant BONSAI_CTX only while weights + scratch + the whole KV cache still fit in global memory.
// Each token costs a K and a V row in every layer, chunk_max() scores per head and a rope row. Never
// below 2048: that is what every device ran before this existed, so it is not a new failure mode.
void DeviceModel::choose_context() {
    cl_ulong gmem = 0;
    clGetDeviceInfo(ocl_.device(), CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, nullptr);
    const double weights = (double)nnb_.bytes();
    const bool kv4 = getenv("BONSAI_KV4") != nullptr;
    const double grp = mali_fwd_ ? m_.head_dim * 2.0 : kv4 ? (2.0 + m_.head_dim / 2.0) : (double)m_.head_dim * ES;
    const double per_tok = (double)m_.layers * 2 * m_.kv_heads * grp +
                           (double)m_.heads * (mali_fwd_ ? mali_mb_ : chunk_max()) * ES + (double)m_.head_dim * 2 * 4;
    const double margin = 512.0 * 1048576.0;   // scratch, logits, prefill buffers, driver
    const double spare = (double)gmem - weights - margin;
    const int fit = spare > 0 ? (int)(spare / per_tok) & ~255 : 0;
    const char* want = getenv("BONSAI_CTX");
    int ctx = want ? atoi(want) : CTX_DEFAULT;
    if (ctx > fit) ctx = fit;
    if (ctx < CTX_DEFAULT) ctx = CTX_DEFAULT;
    CTX_CAP = ctx;
    fprintf(stderr, "[mem] context %d tokens (asked %s, fits %d) — KV %.0f KB/token, %.0f MB total\n",
            CTX_CAP, want ? want : "default", fit, per_tok / 1024.0, per_tok * CTX_CAP / 1048576.0);
    fprintf(stderr, "CTX %d\n", CTX_CAP);
}

int DeviceModel::forward(int token, int pos, bool want_logits) {
    if (pos >= CTX_CAP) {
        fprintf(stderr, "FATAL: pos %d >= KV cap %d\n", pos, CTX_CAP);
        exit(3);
    }
    if (mali_fwd_) { mali_forward(&token, 1, pos, want_logits); return want_logits ? 0 : -1; }
    const int H = m_.hidden, NH = m_.heads, KH = m_.kv_heads,
              D = m_.head_dim, FF = m_.ffn;
    cl_command_queue q = ocl_.queue();
    // From ctr_, not a local: Mali copies the source when the write EXECUTES, long after this
    // function has returned. With a local every token ran at a garbage position (gibberish, or a
    // GPU fault reported as CL -14 at the next read). Adreno copies it at enqueue.
    CLCHECK(clEnqueueWriteBuffer(q, counter_, CL_FALSE, 0, 8, &ctr_[pos], 0,
                                 nullptr, nullptr), "counter");
    prof_.begin();
    if (token >= 0) run_gather(tok_embd_, x_, token, H);
    else            run_gather_dev(tok_embd_, x_, H);
    prof_.end("gather");
    for (int L = 0; L < m_.layers; ++L) {
        LayerW& w = lw_[L];
        // ---- attention ----
        prof_.begin();
        run_rms(x_, w.attn_norm, xb_, 1, H);
        run_xsum(xb_, H);
        prof_.end("norm+xsum");
        prof_.begin();
        run_gemv(w.wqkv, xb_, qkv_, (NH + 2 * KH) * D, H, 0);
        prof_.end("gemv_qkv");
        prof_.begin();
        run_rms(qv_, w.q_norm, qv_, NH, D);   // Qwen3 QK-norm
        run_rms(kv_, w.k_norm, kv_, KH, D);
        run_rope(qv_, kv_, NH, KH, D);
        prof_.end("qknorm+rope");
        prof_.begin();
        if (kv4_) {
            run_kvq4(kv_, kcache_[L], 1, KH, D, pos);
            run_kvq4(vv_, vcache_[L], 1, KH, D, pos);
            run_scores4(qv_, kcache_[L], NH, KH, D, pos + 1);
            run_softmax(NH, pos + 1);
            run_attnout4(vcache_[L], NH, KH, D);
        } else {
            const size_t kvb = (size_t)KH * D * ES;
            CLCHECK(clEnqueueCopyBuffer(q, kv_, kcache_[L], 0, pos * kvb,
                                        kvb, 0, nullptr, nullptr), "kcpy");
            CLCHECK(clEnqueueCopyBuffer(q, vv_, vcache_[L], 0, pos * kvb,
                                        kvb, 0, nullptr, nullptr), "vcpy");
            if (k_dec_attnout_ && !attn2_.any()) {
                run_dec_attention(L, pos);
            } else {
                run_scores(qv_, kcache_[L], NH, KH, D, pos + 1);
                run_softmax(NH, pos + 1);
                run_attnout(vcache_[L], NH, KH, D);
            }
        }
        prof_.end("attention");
        prof_.begin();
        run_xsum(att_, NH * D);
        run_gemv(w.wo, att_, xb2_, H, NH * D, 0);  // K = attn out dim (may != H)
        run_add(x_, xb2_, H);
        prof_.end("gemv_o");
        // ---- ffn ----
        prof_.begin();
        run_rms(x_, w.ffn_norm, xb_, 1, H);
        run_xsum(xb_, H);
        run_gemv_hybrid(w.wgu, xb_, gu_, 2 * FF, H, 0, w.up_host, FF);
        prof_.end("gemv_gateup");
        prof_.begin();
        run_swiglu(gate_, up_, FF);
        run_xsum(gate_, FF);
        run_gemv_hybrid(w.wd, gate_, xb2_, H, FF, 0, w.down_host, H);
        run_add(x_, xb2_, H);
        prof_.end("gemv_down");
        if (pace_layers_) GpuPacer::get().checkpoint(q, "layer");
        else if (decode_split_ && (L + 1) % decode_split_ == 0 && L + 1 < m_.layers) clFinish(q);
    }
    if (!want_logits) return -1;   // in-order queue: no finish needed
    prof_.begin();
    run_rms(x_, out_norm_, xb_, 1, H);
    run_xsum(xb_, H);
    run_gemv(w_out_, xb_, logits_, m_.vocab, H, 0);
    run_argmax(m_.vocab);
    prof_.end("logits+amax");
    if (getenv("BONSAI_TOPK")) print_topk();
    return 0;   // token retrieved via read_token() (possibly lagged)
}

void DeviceModel::prefill(const int* tokens, int M, int pos0) {
    if (pos0 + M > CTX_CAP || M > chunk_max()) {
        fprintf(stderr, "FATAL: prefill past KV cap\n");
        exit(3);
    }
    const int H = m_.hidden, NH = m_.heads, KH = m_.kv_heads,
              D = m_.head_dim, FF = m_.ffn;
    cl_command_queue q = ocl_.queue();
    int ctr[2] = {pos0, pos0 + M};   // a local, so this write must finish before we return
    CLCHECK(clEnqueueWriteBuffer(q, counter_, CL_TRUE, 0, 8, ctr, 0,
                                 nullptr, nullptr), "p.counter");
    CLCHECK(clEnqueueWriteBuffer(q, tokbuf_, CL_TRUE, 0, M * 4, tokens,
                                 0, nullptr, nullptr), "p.toks");
    // GEMM when built; the M_MAX GEMV (q1_gemv_b) otherwise
    auto mm = [&](QW& W, cl_mem x, cl_mem out, int N, int K, int Ntot, int row_off) {
        if (k_gemm_) run_gemm(W, x, out, N, K, Ntot, row_off, M);
        else         run_gemv_b(W, x, out, N, K, Ntot, row_off, M);
    };
    auto piece_t0 = std::chrono::steady_clock::now();
    prof_.begin();
    run_gather_b(tok_embd_, xp_, M, H);
    prof_.end("p.gather");
    for (int L = 0; L < m_.layers; ++L) {
        LayerW& w = lw_[L];
        prof_.begin();
        run_rms(xp_, w.attn_norm, xbp_, M, H);
        run_xsum_b(xbp_, H, M);
        prof_.end("p.norm+xsum");
        prof_.begin();
        mm(w.wqkv, xbp_, qp_, NH * D, H, (NH + 2 * KH) * D, 0);
        mm(w.wqkv, xbp_, kp_, KH * D, H, (NH + 2 * KH) * D, NH * D);
        mm(w.wqkv, xbp_, vp_, KH * D, H, (NH + 2 * KH) * D, (NH + KH) * D);
        prof_.end("p.gemm_qkv");
        prof_.begin();
        run_rms(qp_, w.q_norm, qp_, M * NH, D);
        run_rms(kp_, w.k_norm, kp_, M * KH, D);
        run_rope_m(qp_, kp_, NH, KH, D, M);
        prof_.end("p.qknorm+rope");
        prof_.begin();
        const size_t kvrow = (size_t)KH * D * ES;
        CLCHECK(clEnqueueCopyBuffer(q, kp_, kcache_[L], 0, pos0 * kvrow,
                                    M * kvrow, 0, nullptr, nullptr), "p.k");
        CLCHECK(clEnqueueCopyBuffer(q, vp_, vcache_[L], 0, pos0 * kvrow,
                                    M * kvrow, 0, nullptr, nullptr), "p.v");
        if (k_pf_attnout_) {
            run_pf_attention(L, M, pos0);
        } else {
            run_scores_m(qp_, kcache_[L], NH, KH, D, M, pos0 + M);
            prof_.end("p.scores");
            prof_.begin();
            run_softmax_m(NH, M);
            prof_.end("p.softmax");
            prof_.begin();
            run_attnout_m(vcache_[L], NH, KH, D, M);
        }
        prof_.end("p.attnout");
        prof_.begin();
        run_xsum_b(attp_, NH * D, M);
        mm(w.wo, attp_, xb2p_, H, NH * D, H, 0);  // K = attn out dim
        run_add(xp_, xb2p_, M * H);
        prof_.end("p.gemm_o");
        prof_.begin();
        run_rms(xp_, w.ffn_norm, xbp_, M, H);
        run_xsum_b(xbp_, H, M);
        mm(w.wgu, xbp_, gatep_, FF, H, 2 * FF, 0);
        mm(w.wgu, xbp_, upp_, FF, H, 2 * FF, FF);
        prof_.end("p.gemm_gateup");
        prof_.begin();
        run_swiglu(gatep_, upp_, M * FF);
        run_xsum_b(gatep_, FF, M);
        mm(w.wd, gatep_, xb2p_, H, FF, H, 0);
        run_add(xp_, xb2p_, M * H);
        prof_.end("p.gemm_down");
        if (pace_layers_ && ((L + 1) % pace_every_ == 0 || L + 1 == m_.layers)) {   // one piece (read_prompt_pass)
            clFinish(q);
            const auto now = std::chrono::steady_clock::now();
            GpuPacer::get().note_piece(std::chrono::duration<double, std::milli>(now - piece_t0).count());
            piece_t0 = now;
        }
    }
    // hand the LAST token's hidden state to the M=1 decode state
    CLCHECK(clEnqueueCopyBuffer(q, xp_, x_, (size_t)(M - 1) * H * ES, 0,
                                (size_t)H * ES, 0, nullptr, nullptr), "p.x");
}

// Hand over the queued work, then wait for the piece before it. Two pieces in flight: enough that the
// GPU never waits for the host, few enough that the screen, which needs the same GPU, is drawn in
// between (8 tokens through all layers take 0.3 s on a Galaxy A06), and that Stop, the progress lines
// and the measured time follow the GPU and not the enqueueing.
void DeviceModel::hand_over_piece() {
    cl_event done = nullptr;
    CLCHECK(clEnqueueMarkerWithWaitList(ocl_.queue(), 0, nullptr, &done), "prompt marker");
    clFlush(ocl_.queue());
    if (prompt_ev_) {
        CLCHECK(clWaitForEvents(1, &prompt_ev_), "prompt piece");
        clReleaseEvent(prompt_ev_);
    }
    prompt_ev_ = done;
}

int DeviceModel::read_prompt(const int* tokens, int n, int pos0) {
    if (!mali_fwd_ && pm_ > 1 && n > 1) return read_prompt_pass(tokens, n, pos0);
    const int M = mali_fwd_ ? std::min(n, mali_mb_) : 1;
    const bool paced = prompt_ev_ != nullptr;   // the pass before this one set the pace
    const auto t0 = std::chrono::steady_clock::now();
    if (mali_fwd_) mali_forward(tokens, M, pos0, false);
    else if (!is_mali_ && GpuPacer::get().enabled()) {
        // Adreno in the app (NNOPT_GPU_YIELD=1): enqueueing a whole long prompt let the driver submit
        // it in batches of a second or more, and the screen's frames waited behind them (freezes up
        // to 1.2 s on a Razr 2020 with a 1550-token prompt; chat ANRs in Play vitals). The pacer
        // drains the queue every ~50 ms of layers instead. Same kernels, same order, same results.
        pace_layers_ = true;
        forward(tokens[0], pos0, false);
        pace_layers_ = false;
    }
    else       forward(tokens[0], pos0, false);
    if (!is_mali_) return M;   // Adreno: enqueue everything, as before (the flushes cost it about 10%)
    hand_over_piece();
    if (mali_fwd_ && paced && M == mali_mb_) {
        constexpr double PIECE_MS = 40;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        piece_layers_ = std::max(1, std::min(m_.layers, (int)(PIECE_MS * m_.layers / std::max(ms, 1.0))));
    }
    return M;
}

// One GEMM pass over up to pm_ prompt tokens (prefill()). Without the pacer (CLI, benchmarks) every
// pass has pm_ tokens. In the app (NNOPT_GPU_YIELD=1) one layer of a pass must stay short enough for
// the screen to get the GPU between layers: the first pass has 8 tokens, and each pass sizes the next
// from its own measured time so that a layer takes at most about 2/3 of the pacer's budget; prefill()
// drains after as many layers as fit in that time. A 64-token layer is ~15-30 ms on a Galaxy S26, but
// would be several hundred ms on an Adreno 620, whose passes therefore get fewer tokens.
int DeviceModel::read_prompt_pass(const int* tokens, int n, int pos0) {
    GpuPacer& gp = GpuPacer::get();
    const bool paced = gp.enabled();
    if (paced && !pass_timed_) pm_cur_ = std::min(pm_, 8);
    const int M = std::min(n, paced ? pm_cur_ : pm_);
    const double target = gp.budget_ms() * 2.0 / 3.0;
    // Layers per piece, aiming at 0.8 x budget. A drain costs a 64-token layer about its own run
    // time on an S26 (GPU idle while the host wakes), so short layers share pieces.
    pace_every_ = tok_layer_ms_ > 0 ? std::max(1, (int)(0.8 * gp.budget_ms() / (tok_layer_ms_ * M) + 0.5)) : 1;
    const auto t0 = std::chrono::steady_clock::now();
    pace_layers_ = paced;
    prefill(tokens, M, pos0);
    pace_layers_ = false;
    if (paced) {
        clFinish(ocl_.queue());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        // A short last pass (the prompt's tail) says little about a full one: keep the size unless
        // it ran over. Per-token cost falls as passes grow, so a layer well under target doubles.
        const double layer_ms = ms / m_.layers;
        if (M == pm_cur_ || layer_ms > target) {
            tok_layer_ms_ = std::max(ms / ((double)M * m_.layers), 1e-3);
            const int grow = layer_ms < target / 2 ? 2 * M : 1;
            pm_cur_ = std::max(1, std::min(pm_, std::max(grow, (int)(target / tok_layer_ms_))));
        }
        pass_timed_ = true;
        gp.reset_clock();   // the pass's layers were reported as pieces (prefill); decode starts fresh
    }
    return M;
}

int DeviceModel::read_token() {   // blocking read of the latest argmax result
    int next = -1;
    CLCHECK(clEnqueueReadBuffer(ocl_.queue(), amax_, CL_TRUE, 0, 4, &next,
                                0, nullptr, nullptr), "amax read");
    return next;
}

void DeviceModel::print_topk() {
    std::vector<float> lg(m_.vocab);
#ifdef BONSAI_FP16_STORAGE
    std::vector<uint16_t> lh(m_.vocab);
    CLCHECK(clEnqueueReadBuffer(ocl_.queue(), logits_, CL_TRUE, 0,
                                (size_t)m_.vocab * 2, lh.data(), 0,
                                nullptr, nullptr), "logits read");
    for (int i = 0; i < m_.vocab; ++i) lg[i] = half_to_float(lh[i]);
#else
    CLCHECK(clEnqueueReadBuffer(ocl_.queue(), logits_, CL_TRUE, 0,
                                (size_t)m_.vocab * 4, lg.data(), 0,
                                nullptr, nullptr), "logits read");
#endif
    for (int k = 0; k < 5; ++k) {
        int bi = 0;
        for (int i = 1; i < m_.vocab; ++i) if (lg[i] > lg[bi]) bi = i;
        fprintf(stderr, "  top%d id=%-6d logit=%.6f\n", k, bi, lg[bi]);
        lg[bi] = -1e30f;
    }
}

// "QUALCOMM Adreno(TM) 830" -> 830; 0 for other GPUs. Adreno 6xx drivers name the device just
// "QUALCOMM Adreno(TM)" and put the number in the version ("OpenCL 2.0 Adreno(TM) 650").
static int adreno_model(cl_device_id dev) {
    for (cl_device_info what : {CL_DEVICE_NAME, CL_DEVICE_VERSION}) {
        char s[256] = {0};
        clGetDeviceInfo(dev, what, sizeof(s) - 1, s, nullptr);
        const char* a = strstr(s, "Adreno");
        if (!a) continue;
        while (*a && (*a < '0' || *a > '9')) ++a;
        if (const int m = atoi(a)) return m;
    }
    return 0;
}
// Prompt passes and the new decode attention by default: Adreno 618 and newer (measured faster and
// bit-exact on 619, 620, 650, 7xx, 8xx; slower on 610).
static bool adreno_prompt_passes(cl_device_id dev) { return adreno_model(dev) >= 618; }

void DeviceModel::build_programs(const std::string& kdir) {
    const char* kopts_env = getenv("BONSAI_KERNEL_OPTS");
    std::string kopts = kopts_env ? kopts_env : "";
#ifdef BONSAI_FP16_STORAGE
    kopts += " -DUSE_FP16=1";
#endif
    kopts += " -DMB=8";
    // Opt-in GEMV experiments (v2/v6/v7/lx1) declare 16KB of __local; a GPU
    // with less (PowerVR GE8320: 4KB) rejects the whole program, so leave
    // them out there. The default q1_gemv4 path does not use them.
    cl_ulong lmem = 0;
    clGetDeviceInfo(ocl_.device(), CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, nullptr);
    small_lmem_ = (lmem > 0 && lmem < 32 * 1024) || getenv("BONSAI_SMALL_LMEM") != nullptr;
    if (small_lmem_) kopts += " -DBONSAI_SMALL_LMEM=1";
    auto B = [&](const char* f) {
        cl_program p = ocl_.build_program_from_file(kdir + "/" + f, kopts);
        if (!p) { fprintf(stderr, "FATAL: build %s\n", f); exit(4); }
        return p;
    };
    cl_int err;
    auto K = [&](cl_program p, const char* name) {
        cl_kernel k = clCreateKernel(p, name, &err);
        CLCHECK(err, name);
        return k;
    };
    cl_program pq = B("q1_gemv.cl");
    k_xsum_ = K(pq, "q1_xsum");
    const char* gv = getenv("BONSAI_GEMV");
    k_gemv_ = K(pq, gv ? gv : "q1_gemv4");  // quad-row: x-reuse across 4 rows
    k_gemv_img_ = K(pq, "q1_gemv4_img");
    cl_kernel k_gemv_lx_ = 0;
    use_img_ = getenv("BONSAI_IMG") != nullptr;
    no_xsum_ = getenv("BONSAI_XOR") != nullptr;
    if (no_xsum_) k_gemv_ = K(pq, "q1_gemv4xor");
    if (!small_lmem_) k_gemv7_ = K(pq, "q1_gemv7");
    k_gather_dev_ = K(pq, "q1_row_gather3_dev");
    k_gemv_b_ = K(pq, "q1_gemv_b");
    k_xsum_b_ = K(pq, "q1_xsum_b");
    k_gather_b_ = K(pq, "q1_row_gather_b");
    k_gather_ = K(pq, "q1_row_gather3");
    k_argmax_ = K(pq, "q1_argmax");
    k_rms_ = K(B("rmsnorm.cl"), "rmsnorm_forward");
    k_rope_ = K(B("rope.cl"), "rope_apply_qk");
    cl_program pa = B("attention.cl");
    k_scores_ = K(pa, "gqa_attn_scores");
    k_softmax_ = K(pa, "gqa_softmax");
    k_attnout_ = K(pa, "gqa_attn_out");
    kv4_ = getenv("BONSAI_KV4") != nullptr;
    if (kv4_) {
        k_kvq4_ = K(pa, "kv_quant4");
        k_scores4_ = K(pa, "gqa_attn_scores_kv4");
        k_attnout4_ = K(pa, "gqa_attn_out_kv4");
    }
    k_swiglu_ = K(B("mlp.cl"), "swiglu_inplace");
    k_add_ = K(B("utils.cl"), "element_add");
    // Prompt GEMM. Optional: if the file is missing or does not build, prompts are read one token
    // per pass as before. BONSAI_GEMM_TILE="rows,tokens,bf" picks another kernel of q1_gemm.cl.
    if (const char* t = getenv("BONSAI_GEMM_TILE")) sscanf(t, "%d,%d,%d", &gemm_rn_, &gemm_rm_, &gemm_bf_);
    choose_prompt_pass(kdir + "/q1_gemm.cl", kopts + " -DBF=" + std::to_string(gemm_bf_));
    // Attention kernels of kernels/attn_prefill.cl (fp32 storage only): for prompt passes when the
    // GEMM is on (BONSAI_PF_ATTN=0: attention.cl's), and for decode on Adreno (BONSAI_DEC_ATTN=0/1).
    const char* pfa = getenv("BONSAI_PF_ATTN");
    const char* dea = getenv("BONSAI_DEC_ATTN");
    const bool want_pf = k_gemm_ && !(pfa && pfa[0] == '0');
    const bool want_dec = dea ? dea[0] == '1' : adreno_prompt_passes(ocl_.device());
    if ((want_pf || want_dec) && ES == 4 && m_.heads % m_.kv_heads == 0 &&
        m_.heads / m_.kv_heads <= 8 && m_.head_dim % 4 == 0) {
        if (const char* t = getenv("BONSAI_PF_TT")) pf_tt_ = std::max(1, std::min(8, atoi(t)));
        // tt tokens per thread: pf_tt_ for prompt passes (more K/V reuse), 1 for decode
        auto build = [&](int tt, cl_kernel* sc, cl_kernel* sm, cl_kernel* out, const char* out_name) {
            const std::string o = kopts + " -DNREP=" + std::to_string(m_.heads / m_.kv_heads) +
                                  " -DTT=" + std::to_string(tt);
            cl_program p = ocl_.build_program_from_file(kdir + "/attn_prefill.cl", o);
            if (!p) return false;
            cl_int e1, e2, e3;
            cl_kernel a = clCreateKernel(p, "pf_scores", &e1), b = clCreateKernel(p, "pf_softmax", &e2),
                      c = clCreateKernel(p, out_name, &e3);
            if (e1 != CL_SUCCESS || e2 != CL_SUCCESS || e3 != CL_SUCCESS) return false;
            *sc = a; *sm = b; *out = c;
            return true;
        };
        if (want_pf && !build(pf_tt_, &k_pf_scores_, &k_pf_softmax_, &k_pf_attnout_, "pf_attn_out"))
            k_pf_attnout_ = nullptr;
        if (want_dec && !build(1, &k_dec_scores_, &k_dec_softmax_, &k_dec_attnout_, "dec_attn_out"))
            k_dec_attnout_ = nullptr;
        if ((want_pf && !k_pf_attnout_) || (want_dec && !k_dec_attnout_))
            fprintf(stderr, "[attn] attn_prefill.cl unavailable: attention.cl kernels\n");
    }
    fprintf(stderr, "[attn] prompt passes: %s, decode: %s\n", k_pf_attnout_ ? "attn_prefill.cl" : "attention.cl",
            k_dec_attnout_ ? "attn_prefill.cl" : "attention.cl");
}

// Tokens per prompt pass. The GEMM reads each weight once per pass and needs fewer instructions per
// weight and token than q1_gemv4, so a pass of 64 tokens costs a fraction of 64 single-token passes.
// Default on for Adreno 618 and newer (measured: Adreno 619, Pixel 5, Galaxy S20+, S24, S25 Ultra, S26,
// S26+); Adreno 610 and older and other GPUs keep one token per pass unless BONSAI_PREFILL_M asks (Mali
// reads prompts through its own forward pass; on PowerVR GE8320 the GEMM was slower and not bit-exact).
void DeviceModel::choose_prompt_pass(const std::string& path, const std::string& opts) {
    pm_ = adreno_prompt_passes(ocl_.device()) ? 64 : 1;
    if (const char* e = getenv("BONSAI_PREFILL_M")) pm_ = atoi(e);
    pm_ = std::max(1, std::min(128, pm_));
    if (kv4_) pm_ = 1;   // prefill() writes fp K/V rows; the 4-bit cache is filled token by token
    cl_program gemm = pm_ > 1 ? ocl_.build_program_from_file(path, opts) : nullptr;
    if (gemm) {
        cl_int err;
        const std::string kn = "q1_gemm_r" + std::to_string(gemm_rn_) + "m" + std::to_string(gemm_rm_);
        k_gemm_ = clCreateKernel(gemm, kn.c_str(), &err);
        if (err != CL_SUCCESS) k_gemm_ = nullptr;
    }
    if (pm_ > 1 && !k_gemm_) {
        fprintf(stderr, "[prompt] q1_gemm.cl unavailable: one token per pass\n");
        pm_ = 1;
    }
    pm_cur_ = pm_;
    fprintf(stderr, "[prompt] up to %d tokens per pass%s\n", pm_,
            pm_ > 1 ? (" (GEMM tile " + std::to_string(gemm_rn_) + "x" + std::to_string(gemm_rm_) + ")").c_str() : "");
}

cl_mem DeviceModel::make_bits_image(cl_mem buf, size_t texels) {
    // Only the opt-in image GEMV (BONSAI_IMG) reads this. Creating it
    // unconditionally killed the engine on PowerVR GE8320, whose
    // image1d_buffer limit is far below the embedding's texel count.
    if (!use_img_) return nullptr;
    cl_image_format fmt{CL_RGBA, CL_UNSIGNED_INT32};   // uint4 = one unit
    cl_image_desc d{};
    d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    d.image_width = texels;
    d.buffer = buf;
    cl_int err;
    cl_mem img = clCreateImage(ocl_.context(), CL_MEM_READ_ONLY, &fmt, &d,
                               nullptr, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "WARN: bits image err %d (%zu texels); image GEMV disabled\n", err, texels);
        use_img_ = false;
        return nullptr;
    }
    return img;
}

cl_mem DeviceModel::upload(const void* p, size_t n, const char* what) {
    cl_int err;
    cl_mem m = clCreateBuffer(ocl_.context(),
                              CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n,
                              (void*)p, &err);
    CLCHECK(err, what);
    return m;
}

cl_mem DeviceModel::scratch(size_t n, const char* what) {
    cl_int err;
    cl_mem m = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, n, nullptr, &err);
    CLCHECK(err, what);
    return m;
}

// K-MAJOR TRANSPOSE at upload: bits_t[u][row], scales_t[u][row] — adjacent GEMV lanes (rows) read
// adjacent words: coalesced. Several tensors that share K are stacked along the row dimension.
// The work is memory traffic, so rows are handled in blocks (each block writes short runs instead
// of one unit per stride) and the blocks are spread over up to max_threads threads.
static void split_units(const std::vector<const Tensor*>& ts, size_t U, size_t Ntot,
                        uint8_t* bits, uint8_t* scales, int max_threads) {
    constexpr size_t BLK = 64;
    struct Job { const uint8_t* src; size_t base, r0, r1; };
    std::vector<Job> jobs;
    size_t base = 0;
    for (const Tensor* t : ts) {
        const size_t N = (size_t)t->ne(1);
        for (size_t r = 0; r < N; r += BLK) jobs.push_back({t->data, base, r, std::min(N, r + BLK)});
        base += N;
    }
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
            const Job& b = jobs[j];
            for (size_t u = 0; u < U; ++u) {
                const uint8_t* unit = b.src + (b.r0 * U + u) * 18;
                size_t dst = u * Ntot + b.base + b.r0;
                for (size_t r = b.r0; r < b.r1; ++r, ++dst, unit += U * 18) {
                    memcpy(scales + dst * 2, unit, 2);
                    memcpy(bits + dst * 16, unit + 2, 16);
                }
            }
        }
    };
    const int nt = std::max(1, std::min({max_threads, (int)std::thread::hardware_concurrency(), (int)(jobs.size() / 4)}));
    std::vector<std::thread> th;
    for (int i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

DeviceModel::QW DeviceModel::upload_q1_fused(const std::vector<std::string>& names) {
    std::vector<const Tensor*> ts;
    size_t U = 0, Ntot = 0;
    for (const auto& n : names) {
        ts.push_back(&nnb_.get(n));
        U = (size_t)ts.back()->ne(0) / 128;
        Ntot += (size_t)ts.back()->ne(1);
    }
    const size_t nb = U * Ntot * 16, ns = U * Ntot * 2;
    QW w;
    if (mali_fwd_) {
        // CPU and GPU share memory here: write the buffer in place instead of building a copy.
        cl_int e1, e2, e3, e4;
        cl_command_queue q = ocl_.queue();
        w.bits = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, nb, nullptr, &e1);
        w.scales = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, ns, nullptr, &e2);
        CLCHECK(e1, names[0].c_str());
        CLCHECK(e2, names[0].c_str());
        void* pb = clEnqueueMapBuffer(q, w.bits, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, nb, 0, nullptr, nullptr, &e3);
        void* ps = clEnqueueMapBuffer(q, w.scales, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, ns, 0, nullptr, nullptr, &e4);
        CLCHECK(e3, "map bits");
        CLCHECK(e4, "map scales");
        split_units(ts, U, Ntot, (uint8_t*)pb, (uint8_t*)ps, 4);
        CLCHECK(clEnqueueUnmapMemObject(q, w.bits, pb, 0, nullptr, nullptr), "unmap bits");
        CLCHECK(clEnqueueUnmapMemObject(q, w.scales, ps, 0, nullptr, nullptr), "unmap scales");
        // The file's pages are no longer needed; on a 4 GB phone they are the difference between
        // staying alive and being killed.
        for (const Tensor* t : ts) nnb_.forget(*t);
    } else {
        std::vector<uint8_t> bits(nb), scales(ns);
        // One thread reads the file front to back: four made a Galaxy S23 start 0.25 s later when the
        // file was not in the page cache, and were no faster when it was.
        split_units(ts, U, Ntot, bits.data(), scales.data(), 1);
        w.bits = upload(bits.data(), nb, (names[0] + ".bits").c_str());
        w.scales = upload(scales.data(), ns, (names[0] + ".scales").c_str());
    }
    w.bits_img = make_bits_image(w.bits, nb / 16);
    return w;
}

DeviceModel::QW DeviceModel::upload_q1(const std::string& n) { return upload_q1_fused({n}); }

void DeviceModel::upload_weights() {
    auto Q = [&](const std::string& n) { return upload_q1(n); };
    auto F = [&](const std::string& n) {
        const Tensor& t = nnb_.get(n);
#ifdef BONSAI_FP16_STORAGE
        const size_t cnt = t.nbytes / 4;
        std::vector<uint16_t> h(cnt);
        const float* f = (const float*)t.data;
        for (size_t i = 0; i < cnt; ++i) h[i] = float_to_half(f[i]);
        return upload(h.data(), cnt * 2, n.c_str());
#else
        return upload(t.data, t.nbytes, n.c_str());
#endif
    };
    for (int L = 0; L < m_.layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        LayerW w;
        w.wqkv = upload_q1_fused({p + "attn_q.weight", p + "attn_k.weight",
                                  p + "attn_v.weight"});
        w.wo = Q(p + "attn_output.weight");
        w.wgu = upload_q1_fused({p + "ffn_gate.weight", p + "ffn_up.weight"});
        w.wd = Q(p + "ffn_down.weight");
        w.attn_norm = F(p + "attn_norm.weight");
        w.ffn_norm = F(p + "ffn_norm.weight");
        w.q_norm = F(p + "attn_q_norm.weight");
        w.k_norm = F(p + "attn_k_norm.weight");
        w.up_host = nnb_.get(p + "ffn_up.weight").data;      // hybrid CPU slice
        w.down_host = nnb_.get(p + "ffn_down.weight").data;  // hybrid CPU slice
        lw_.push_back(w);
    }
    tok_embd_ = Q("token_embd.weight");
    // Tied embeddings (e.g. Bonsai-4B): no output.weight → logits reuse the
    // token_embd matrix (same [hidden, vocab] Q1 layout).
    w_out_ = nnb_.has("output.weight") ? Q("output.weight") : tok_embd_;
    out_norm_ = F("output_norm.weight");
}

void DeviceModel::make_scratch() {
    const int H = m_.hidden, D = m_.head_dim;
    const size_t es = ES;
    x_ = scratch(H * es, "x");
    xb_ = scratch(H * es, "xb");
    xb2_ = scratch(H * es, "xb2");
    qkv_ = scratch((m_.heads + 2 * m_.kv_heads) * D * es, "qkv");
    cl_int serr;
    cl_buffer_region rq{0, (size_t)m_.heads * D * es};
    cl_buffer_region rk{(size_t)m_.heads * D * es, (size_t)m_.kv_heads * D * es};
    cl_buffer_region rv{(size_t)(m_.heads + m_.kv_heads) * D * es,
                        (size_t)m_.kv_heads * D * es};
    qv_ = clCreateSubBuffer(qkv_, 0, CL_BUFFER_CREATE_TYPE_REGION, &rq, &serr);
    CLCHECK(serr, "sub q");
    kv_ = clCreateSubBuffer(qkv_, 0, CL_BUFFER_CREATE_TYPE_REGION, &rk, &serr);
    CLCHECK(serr, "sub k");
    vv_ = clCreateSubBuffer(qkv_, 0, CL_BUFFER_CREATE_TYPE_REGION, &rv, &serr);
    CLCHECK(serr, "sub v");
    att_ = scratch(m_.heads * D * es, "att");
    const size_t PM = (size_t)chunk_max();
    scores_ = scratch((size_t)m_.heads * PM * CTX_CAP * es, "scores");
    gu_ = scratch((size_t)2 * m_.ffn * es, "gu");
    cl_buffer_region rg{0, (size_t)m_.ffn * es};
    cl_buffer_region ru{(size_t)m_.ffn * es, (size_t)m_.ffn * es};
    gate_ = clCreateSubBuffer(gu_, 0, CL_BUFFER_CREATE_TYPE_REGION, &rg, &serr);
    CLCHECK(serr, "sub gate");
    up_ = clCreateSubBuffer(gu_, 0, CL_BUFFER_CREATE_TYPE_REGION, &ru, &serr);
    CLCHECK(serr, "sub up");
    logits_ = scratch((size_t)m_.vocab * es, "logits");
    xsum_ = scratch((m_.ffn / 64) * 4, "xsum");
    counter_ = scratch(8, "counter");
    amax_ = scratch(4, "amax");
    // batched-prefill scratch (chunk_max() tokens per pass)
    xp_ = scratch(PM * H * es, "xp");
    xbp_ = scratch(PM * H * es, "xbp");
    xb2p_ = scratch(PM * H * es, "xb2p");
    qp_ = scratch(PM * m_.heads * D * es, "qp");
    kp_ = scratch(PM * m_.kv_heads * D * es, "kp");
    vp_ = scratch(PM * m_.kv_heads * D * es, "vp");
    attp_ = scratch(PM * m_.heads * D * es, "attp");
    gatep_ = scratch(PM * m_.ffn * es, "gatep");
    upp_ = scratch(PM * m_.ffn * es, "upp");
    xsump_ = scratch(PM * (std::max(m_.ffn, m_.heads * D) / 64) * 4, "xsump");
    tokbuf_ = scratch(PM * 4, "tokbuf");
    // 4-bit KV: per (token,kv-head) group = 2B scale + head_dim/2 nibbles.
    const bool kv4 = getenv("BONSAI_KV4") != nullptr;
    const size_t grp = kv4 ? (2 + (size_t)m_.head_dim / 2) : (size_t)m_.head_dim * es;
    const size_t kvb = (size_t)CTX_CAP * m_.kv_heads * grp;
    for (int L = 0; L < m_.layers; ++L) {
        kcache_.push_back(scratch(kvb, "kcache"));
        vcache_.push_back(scratch(kvb, "vcache"));
    }
}

void DeviceModel::make_rope_tables() {
    // Host-side YaRN math (identical to the token-exact P1 RopeYarn).
    RopeYarn ry;
    ry.init(m_.rope_theta, m_.yarn_factor, m_.head_dim, m_.yarn_orig_ctx);
    const int D = m_.head_dim, half = D / 2;
    std::vector<float> ct((size_t)CTX_CAP * D), st((size_t)CTX_CAP * D);
    for (int pos = 0; pos < CTX_CAP; ++pos)
        for (int i = 0; i < half; ++i) {
            float c, s;
            ry.at(pos, i, &c, &s);
            ct[(size_t)pos * D + i] = c;
            st[(size_t)pos * D + i] = s;
            ct[(size_t)pos * D + i + half] = c;   // kernel reads i<half only
            st[(size_t)pos * D + i + half] = s;
        }
#ifdef BONSAI_FP16_STORAGE
    std::vector<uint16_t> ch(ct.size()), sh(st.size());
    for (size_t i = 0; i < ct.size(); ++i) { ch[i] = float_to_half(ct[i]); sh[i] = float_to_half(st[i]); }
    cos_ = upload(ch.data(), ch.size() * 2, "cos");
    sin_ = upload(sh.data(), sh.size() * 2, "sin");
#else
    cos_ = upload(ct.data(), ct.size() * 4, "cos");
    sin_ = upload(st.data(), st.size() * 4, "sin");
#endif
}
