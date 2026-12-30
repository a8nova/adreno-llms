// DeviceModel attention dispatch: RoPE, GQA scores/softmax/attn-out, and the
// 4-bit-KV variants. Decode (M=1) and batched-prefill (M) paths.
#include "model.h"

void DeviceModel::run_rope_m(cl_mem qb, cl_mem kb, int NH, int KH, int D, int M) {
    int a = 0;
    arg(k_rope_, a++, sizeof(cl_mem), &qb, "rm.q");
    arg(k_rope_, a++, sizeof(cl_mem), &kb, "rm.k");
    arg(k_rope_, a++, sizeof(cl_mem), &cos_, "rm.c");
    arg(k_rope_, a++, sizeof(cl_mem), &sin_, "rm.s");
    arg(k_rope_, a++, sizeof(int), &M, "rm.sq");
    arg(k_rope_, a++, sizeof(int), &NH, "rm.qh");
    arg(k_rope_, a++, sizeof(int), &KH, "rm.kh");
    arg(k_rope_, a++, sizeof(int), &D, "rm.d");
    arg(k_rope_, a++, sizeof(cl_mem), &counter_, "rm.ctr");
    size_t pairs = (size_t)M * (NH + KH) * (D / 2);
    run1(k_rope_, (pairs + 63) / 64 * 64, 64, "rope_m");
}

void DeviceModel::run_scores_m(cl_mem qb, cl_mem kc, int NH, int KH, int D, int M,
                  int seq_k) {
    int a = 0;
    float scale = 1.0f / sqrtf((float)D);
    arg(k_scores_, a++, sizeof(cl_mem), &qb, "sm.q");
    arg(k_scores_, a++, sizeof(cl_mem), &kc, "sm.k");
    arg(k_scores_, a++, sizeof(cl_mem), &scores_, "sm.s");
    arg(k_scores_, a++, sizeof(int), &M, "sm.sq");
    arg(k_scores_, a++, sizeof(cl_mem), &counter_, "sm.ctr");
    arg(k_scores_, a++, sizeof(int), &NH, "sm.qh");
    arg(k_scores_, a++, sizeof(int), &KH, "sm.kh");
    arg(k_scores_, a++, sizeof(int), &D, "sm.d");
    arg(k_scores_, a++, sizeof(float), &scale, "sm.sc");
    size_t g[3] = {(size_t)NH, (size_t)M, (size_t)seq_k};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k_scores_, 3, nullptr, g,
                                   nullptr, 0, nullptr, nullptr), "scores_m");
}

void DeviceModel::run_softmax_m(int NH, int M) {
    int a = 0, rows = NH * M;
    arg(k_softmax_, a++, sizeof(cl_mem), &scores_, "smx.s");
    arg(k_softmax_, a++, sizeof(int), &M, "smx.sq");
    arg(k_softmax_, a++, sizeof(cl_mem), &counter_, "smx.ctr");
    arg(k_softmax_, a++, sizeof(int), &rows, "smx.r");
    run1(k_softmax_, rows, 0, "softmax_m");
}

void DeviceModel::run_attnout_m(cl_mem vc, int NH, int KH, int D, int M) {
    int a = 0;
    arg(k_attnout_, a++, sizeof(cl_mem), &scores_, "am.s");
    arg(k_attnout_, a++, sizeof(cl_mem), &vc, "am.v");
    arg(k_attnout_, a++, sizeof(cl_mem), &attp_, "am.o");
    arg(k_attnout_, a++, sizeof(int), &M, "am.sq");
    arg(k_attnout_, a++, sizeof(cl_mem), &counter_, "am.ctr");
    arg(k_attnout_, a++, sizeof(int), &NH, "am.qh");
    arg(k_attnout_, a++, sizeof(int), &KH, "am.kh");
    arg(k_attnout_, a++, sizeof(int), &D, "am.d");
    size_t g[3] = {(size_t)NH, (size_t)M, (size_t)(D / 4)};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k_attnout_, 3, nullptr, g,
                                   nullptr, 0, nullptr, nullptr), "attnout_m");
}

void DeviceModel::run_kvq4(cl_mem src, cl_mem dst, int rows, int KH, int D, int dst_off) {
    int a = 0;
    arg(k_kvq4_, a++, sizeof(cl_mem), &src, "q4.s");
    arg(k_kvq4_, a++, sizeof(cl_mem), &dst, "q4.d");
    arg(k_kvq4_, a++, sizeof(int), &rows, "q4.r");
    arg(k_kvq4_, a++, sizeof(int), &KH, "q4.kh");
    arg(k_kvq4_, a++, sizeof(int), &D, "q4.d");
    arg(k_kvq4_, a++, sizeof(int), &dst_off, "q4.off");
    run2(k_kvq4_, (size_t)rows, (size_t)KH, "kvq4");
}

void DeviceModel::run_scores4(cl_mem qb, cl_mem kc, int NH, int KH, int D, int seq_k) {
    int a = 0, seq_q = 1;
    float scale = 1.0f / sqrtf((float)D);
    arg(k_scores4_, a++, sizeof(cl_mem), &qb, "s4.q");
    arg(k_scores4_, a++, sizeof(cl_mem), &kc, "s4.k");
    arg(k_scores4_, a++, sizeof(cl_mem), &scores_, "s4.s");
    arg(k_scores4_, a++, sizeof(int), &seq_q, "s4.sq");
    arg(k_scores4_, a++, sizeof(cl_mem), &counter_, "s4.ctr");
    arg(k_scores4_, a++, sizeof(int), &NH, "s4.qh");
    arg(k_scores4_, a++, sizeof(int), &KH, "s4.kh");
    arg(k_scores4_, a++, sizeof(int), &D, "s4.d");
    arg(k_scores4_, a++, sizeof(float), &scale, "s4.sc");
    size_t g[3] = {(size_t)NH, 1, (size_t)seq_k};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k_scores4_, 3, nullptr, g,
                                   nullptr, 0, nullptr, nullptr), "scores4");
}

void DeviceModel::run_attnout4(cl_mem vc, int NH, int KH, int D) {
    int a = 0, seq_q = 1;
    arg(k_attnout4_, a++, sizeof(cl_mem), &scores_, "a4.s");
    arg(k_attnout4_, a++, sizeof(cl_mem), &vc, "a4.v");
    arg(k_attnout4_, a++, sizeof(cl_mem), &att_, "a4.o");
    arg(k_attnout4_, a++, sizeof(int), &seq_q, "a4.sq");
    arg(k_attnout4_, a++, sizeof(cl_mem), &counter_, "a4.ctr");
    arg(k_attnout4_, a++, sizeof(int), &NH, "a4.qh");
    arg(k_attnout4_, a++, sizeof(int), &KH, "a4.kh");
    arg(k_attnout4_, a++, sizeof(int), &D, "a4.d");
    size_t g[3] = {(size_t)NH, 1, (size_t)(D / 4)};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k_attnout4_, 3, nullptr, g,
                                   nullptr, 0, nullptr, nullptr), "attnout4");
}

void DeviceModel::run_rope(cl_mem qb, cl_mem kb, int NH, int KH, int D) {
    int a = 0, seq_q = 1;
    arg(k_rope_, a++, sizeof(cl_mem), &qb, "ro.q");
    arg(k_rope_, a++, sizeof(cl_mem), &kb, "ro.k");
    arg(k_rope_, a++, sizeof(cl_mem), &cos_, "ro.c");
    arg(k_rope_, a++, sizeof(cl_mem), &sin_, "ro.s");
    arg(k_rope_, a++, sizeof(int), &seq_q, "ro.sq");
    arg(k_rope_, a++, sizeof(int), &NH, "ro.qh");
    arg(k_rope_, a++, sizeof(int), &KH, "ro.kh");
    arg(k_rope_, a++, sizeof(int), &D, "ro.d");
    arg(k_rope_, a++, sizeof(cl_mem), &counter_, "ro.ctr");
    size_t pairs = (size_t)(NH + KH) * (D / 2);
    run1(k_rope_, (pairs + 63) / 64 * 64, 64, "rope");
}

void DeviceModel::run_scores(cl_mem qb, cl_mem kc, int NH, int KH, int D, int seq_k) {
    attn_seq_k_ = seq_k;
    if (attn2_.scores(ocl_.queue(), kprof_, qb, kc, scores_, counter_, NH, KH, D, seq_k)) return;
    int a = 0, seq_q = 1;
    float scale = 1.0f / sqrtf((float)D);
    arg(k_scores_, a++, sizeof(cl_mem), &qb, "sc.q");
    arg(k_scores_, a++, sizeof(cl_mem), &kc, "sc.k");
    arg(k_scores_, a++, sizeof(cl_mem), &scores_, "sc.s");
    arg(k_scores_, a++, sizeof(int), &seq_q, "sc.sq");
    arg(k_scores_, a++, sizeof(cl_mem), &counter_, "sc.ctr");
    arg(k_scores_, a++, sizeof(int), &NH, "sc.qh");
    arg(k_scores_, a++, sizeof(int), &KH, "sc.kh");
    arg(k_scores_, a++, sizeof(int), &D, "sc.d");
    arg(k_scores_, a++, sizeof(float), &scale, "sc.sc");
    size_t g[3] = {(size_t)NH, 1, (size_t)seq_k};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k_scores_, 3, nullptr, g,
                                   nullptr, 0, nullptr, kprof_.next(k_scores_)), "scores");
}

void DeviceModel::run_softmax(int NH, int seq_k) {
    (void)seq_k;
    if (attn2_.softmax(ocl_.queue(), kprof_, scores_, counter_, NH)) return;
    int a = 0, seq_q = 1, rows = NH;
    arg(k_softmax_, a++, sizeof(cl_mem), &scores_, "sm.s");
    arg(k_softmax_, a++, sizeof(int), &seq_q, "sm.sq");
    arg(k_softmax_, a++, sizeof(cl_mem), &counter_, "sm.ctr");
    arg(k_softmax_, a++, sizeof(int), &rows, "sm.r");
    run1(k_softmax_, NH, 0, "softmax");
}

void DeviceModel::run_attnout(cl_mem vc, int NH, int KH, int D) {
    if (attn2_.attn_out(ocl_.queue(), kprof_, scores_, vc, att_, counter_, NH, KH, D, attn_seq_k_)) return;
    int a = 0, seq_q = 1;
    arg(k_attnout_, a++, sizeof(cl_mem), &scores_, "ao.s");
    arg(k_attnout_, a++, sizeof(cl_mem), &vc, "ao.v");
    arg(k_attnout_, a++, sizeof(cl_mem), &att_, "ao.o");
    arg(k_attnout_, a++, sizeof(int), &seq_q, "ao.sq");
    arg(k_attnout_, a++, sizeof(cl_mem), &counter_, "ao.ctr");
    arg(k_attnout_, a++, sizeof(int), &NH, "ao.qh");
    arg(k_attnout_, a++, sizeof(int), &KH, "ao.kh");
    arg(k_attnout_, a++, sizeof(int), &D, "ao.d");
    size_t g[3] = {(size_t)NH, 1, (size_t)(D / 4)};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k_attnout_, 3, nullptr, g,
                                   nullptr, 0, nullptr, kprof_.next(k_attnout_)), "attnout");
}

// attn_prefill.cl scores + softmax for M tokens at positions pos0.. (M = 1: one decode token), with
// the kernels of the program built for tt tokens per thread.
void DeviceModel::run_attn_scores_softmax(cl_kernel ksc, cl_kernel ksm, int tt, cl_mem qb, cl_mem kc, int M, int pos0) {
    const int NH = m_.heads, KH = m_.kv_heads, D = m_.head_dim, S = pos0 + M;
    const float scale = 1.0f / sqrtf((float)D);
    const size_t groups = (size_t)KH * ((M + tt - 1) / tt);
    int a = 0;
    arg(ksc, a++, sizeof(cl_mem), &qb, "ps.q");
    arg(ksc, a++, sizeof(cl_mem), &kc, "ps.k");
    arg(ksc, a++, sizeof(cl_mem), &scores_, "ps.s");
    arg(ksc, a++, sizeof(int), &pos0, "ps.p0");
    arg(ksc, a++, sizeof(int), &M, "ps.M");
    arg(ksc, a++, sizeof(int), &NH, "ps.nh");
    arg(ksc, a++, sizeof(int), &KH, "ps.kh");
    arg(ksc, a++, sizeof(int), &D, "ps.d");
    arg(ksc, a++, sizeof(float), &scale, "ps.sc");
    size_t g[2] = {((size_t)S + 63) / 64 * 64, groups}, l[2] = {64, 1};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), ksc, 2, nullptr, g, l, 0, nullptr,
                                   kprof_.next(ksc)), "pf_scores");
    prof_.end(M > 1 ? "p.scores" : "scores");
    prof_.begin();
    a = 0;
    arg(ksm, a++, sizeof(cl_mem), &scores_, "px.s");
    arg(ksm, a++, sizeof(int), &S, "px.S");
    run1(ksm, (size_t)NH * M * 64, 64, "pf_softmax");
    prof_.end(M > 1 ? "p.softmax" : "softmax");
    prof_.begin();
}

// Prompt-pass attention (kernels/attn_prefill.cl): scores, softmax and attn-out for the M tokens of
// a pass at positions pos0.., same per-element arithmetic as the decode kernels.
void DeviceModel::run_pf_attention(int L, int M, int pos0) {
    const int NH = m_.heads, KH = m_.kv_heads, D = m_.head_dim;
    run_attn_scores_softmax(k_pf_scores_, k_pf_softmax_, pf_tt_, qp_, kcache_[L], M, pos0);
    const size_t groups = (size_t)KH * ((M + pf_tt_ - 1) / pf_tt_);
    int a = 0;
    arg(k_pf_attnout_, a++, sizeof(cl_mem), &scores_, "po.s");
    arg(k_pf_attnout_, a++, sizeof(cl_mem), &vcache_[L], "po.v");
    arg(k_pf_attnout_, a++, sizeof(cl_mem), &attp_, "po.o");
    arg(k_pf_attnout_, a++, sizeof(int), &pos0, "po.p0");
    arg(k_pf_attnout_, a++, sizeof(int), &M, "po.M");
    arg(k_pf_attnout_, a++, sizeof(int), &NH, "po.nh");
    arg(k_pf_attnout_, a++, sizeof(int), &KH, "po.kh");
    arg(k_pf_attnout_, a++, sizeof(int), &D, "po.d");
    size_t g[2] = {(size_t)D / 4, groups}, l[2] = {(size_t)D / 4, 1};
    CLCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k_pf_attnout_, 2, nullptr, g, l, 0, nullptr,
                                   kprof_.next(k_pf_attnout_)), "pf_attnout");
}

// Decode attention for the token at pos (its K/V row already in the cache): a K or V row is read
// once per GQA group instead of once per query head, softmax runs on a work-group per head. Same
// per-element arithmetic as gqa_attn_scores / gqa_softmax / gqa_attn_out.
void DeviceModel::run_dec_attention(int L, int pos) {
    const int KH = m_.kv_heads, D = m_.head_dim, S = pos + 1;
    run_attn_scores_softmax(k_dec_scores_, k_dec_softmax_, 1, qv_, kcache_[L], 1, pos);
    int a = 0;
    arg(k_dec_attnout_, a++, sizeof(cl_mem), &scores_, "do.s");
    arg(k_dec_attnout_, a++, sizeof(cl_mem), &vcache_[L], "do.v");
    arg(k_dec_attnout_, a++, sizeof(cl_mem), &att_, "do.o");
    arg(k_dec_attnout_, a++, sizeof(int), &S, "do.S");
    arg(k_dec_attnout_, a++, sizeof(int), &KH, "do.kh");
    arg(k_dec_attnout_, a++, sizeof(int), &D, "do.d");
    run1(k_dec_attnout_, ((size_t)KH * D + 63) / 64 * 64, 64, "dec_attnout");
}
