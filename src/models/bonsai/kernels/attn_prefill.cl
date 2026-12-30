// Attention for a prompt pass of M tokens (positions pos0 .. pos0+M-1), all heads.
//
// Same arithmetic as the decode kernels in attention.cl, element by element, so the K/V rows and the
// hidden states a pass leaves behind are the floats M single-token passes would have left:
//   score  = scale * (q[0]*k[0] + q[1]*k[1] + ... + q[D-1]*k[D-1]), added in that order
//   out[d] = p[0]*v[0][d] + p[1]*v[1][d] + ...,                     added in key order
// What changes is only who computes what: a lane does several (head, token) rows for one key (scores)
// or one float4 of the output for several (head, token) rows (attn-out), so a K or V row is read once
// for the 4 query heads that share it (GQA) and for several prompt tokens.
//
// Layouts as attention.cl: q [M][NH][D], k/v cache [ctx][KH][D], scores [NH][M][S] with S = pos0+M,
// out [M][NH][D]. Keys past a token's own position get -FLT_MAX (exp -> 0, as gqa_attn_scores does);
// attn-out skips keys no token of its group can see (adding 0 * v would not change the sum).
// GQA group size is NREP (compile-time, 1..8), TT tokens per lane. No extensions, no local memory.
#ifdef BONSAI_NO_FMA
#pragma OPENCL FP_CONTRACT OFF
#endif
#ifndef NREP
#define NREP 4
#endif
#ifndef TT
#define TT 2
#endif

// grid: dim0 = keys (lanes), dim1 = kv head * token groups of TT
__kernel void pf_scores(__global const float* q, __global const float* k_cache, __global float* scores,
                        const int pos0, const int M, const int NH, const int KH, const int D,
                        const float scale) {
    const int tk = (int)get_global_id(0);
    const int S = pos0 + M;
    const int ngrp = (M + TT - 1) / TT;
    const int kvh = (int)get_global_id(1) / ngrp, t0 = ((int)get_global_id(1) % ngrp) * TT;
    if (tk >= S || kvh >= KH) return;
    const __global float* kr = k_cache + ((long)tk * KH + kvh) * D;
    float acc[NREP][TT];
    for (int r = 0; r < NREP; ++r)
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
    const int tq_last = min(t0 + TT, M) - 1;
    if (tk <= pos0 + tq_last) {
        const __global float* qb = q + (long)kvh * NREP * D;
        for (int d4 = 0; d4 < D / 4; ++d4) {
            const float4 k4 = vload4(d4, kr);
            #pragma unroll
            for (int t = 0; t < TT; ++t) {
                const int tq = min(t0 + t, M - 1);
                #pragma unroll
                for (int r = 0; r < NREP; ++r) {
                    const float4 q4 = vload4(d4, qb + ((long)tq * NH + r) * D);
                    float a = acc[r][t];
                    a += q4.x * k4.x;
                    a += q4.y * k4.y;
                    a += q4.z * k4.z;
                    a += q4.w * k4.w;
                    acc[r][t] = a;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        const int tq = t0 + t;
        if (tq >= M) break;
        #pragma unroll
        for (int r = 0; r < NREP; ++r) {
            const long idx = ((long)(kvh * NREP + r) * M + tq) * S + tk;
            scores[idx] = tk > pos0 + tq ? -3.402823466e+38f : acc[r][t] * scale;
        }
    }
}

// Softmax over each row of scores: max, then exp in place, then the sum in key order by one lane,
// then the scaling. The exp values and the sum are the same floats gqa_softmax computes (it sums in
// key order too); only the max and the exp/scale passes run on all lanes.
#define SMW 64
__kernel __attribute__((reqd_work_group_size(SMW, 1, 1)))
void pf_softmax(__global float* scores, const int S) {
    const int row = (int)get_group_id(0), l = (int)get_local_id(0);
    __global float* p = scores + (long)row * S;
    __local float red[SMW];
    float m = -3.402823466e+38f;
    for (int c = l; c < S; c += SMW) m = fmax(m, p[c]);
    red[l] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = SMW / 2; s > 0; s >>= 1) {
        if (l < s) red[l] = fmax(red[l], red[l + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float maxv = red[0];
    for (int c = l; c < S; c += SMW) p[c] = exp(p[c] - maxv);
    barrier(CLK_GLOBAL_MEM_FENCE);
    __local float inv_l;
    if (l == 0) {
        float sum = 0.0f;
        for (int c = 0; c < S; ++c) sum += p[c];
        inv_l = 1.0f / (sum + 1e-20f);
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    const float inv = inv_l;
    for (int c = l; c < S; c += SMW) p[c] = p[c] * inv;
}

// grid: dim0 = D/4 lanes (float4 of the output), dim1 = kv head * token groups of TT
__kernel void pf_attn_out(__global const float* scores, __global const float* v_cache, __global float* out,
                          const int pos0, const int M, const int NH, const int KH, const int D) {
    const int d4 = (int)get_global_id(0);
    const int S = pos0 + M;
    const int ngrp = (M + TT - 1) / TT;
    const int kvh = (int)get_global_id(1) / ngrp, t0 = ((int)get_global_id(1) % ngrp) * TT;
    if (d4 >= D / 4 || kvh >= KH) return;
    float4 acc[NREP][TT];
    for (int r = 0; r < NREP; ++r)
        for (int t = 0; t < TT; ++t) acc[r][t] = (float4)(0.0f);
    const int tq_last = min(t0 + TT, M) - 1;
    const int last = pos0 + tq_last;           // keys after this are 0 for every token here
    for (int tk = 0; tk <= last; ++tk) {
        const float4 v = vload4(0, v_cache + ((long)tk * KH + kvh) * D + d4 * 4);
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int tq = min(t0 + t, M - 1);
            #pragma unroll
            for (int r = 0; r < NREP; ++r) {
                const float p = scores[((long)(kvh * NREP + r) * M + tq) * S + tk];
                acc[r][t].x += p * v.x;
                acc[r][t].y += p * v.y;
                acc[r][t].z += p * v.z;
                acc[r][t].w += p * v.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        const int tq = t0 + t;
        if (tq >= M) break;
        #pragma unroll
        for (int r = 0; r < NREP; ++r)
            vstore4(acc[r][t], 0, out + ((long)tq * NH + kvh * NREP + r) * D + d4 * 4);
    }
}

// Decode (one token at position pos, S = pos + 1 keys) attn-out: lane = (kv head, d) for the NREP
// heads sharing that V column, so a V row is read once per GQA group and a work-group's loads are
// one contiguous row. Each output is still p[0]*v[0] + p[1]*v[1] + ... in key order.
// grid: dim0 = KH * D lanes (work-groups of 64), scores [NH][S], out [NH][D].
__kernel void dec_attn_out(__global const float* scores, __global const float* v_cache, __global float* out,
                           const int S, const int KH, const int D) {
    const int i = (int)get_global_id(0);
    if (i >= KH * D) return;
    const int kvh = i / D, d = i % D;
    const __global float* vp = v_cache + (long)kvh * D + d;
    const long vstride = (long)KH * D;
    const __global float* pp = scores + (long)kvh * NREP * S;
    float acc[NREP];
    for (int r = 0; r < NREP; ++r) acc[r] = 0.0f;
    int tk = 0;
    for (; tk + 4 <= S; tk += 4) {
        const float v0 = vp[(tk + 0) * vstride], v1 = vp[(tk + 1) * vstride],
                    v2 = vp[(tk + 2) * vstride], v3 = vp[(tk + 3) * vstride];
        #pragma unroll
        for (int r = 0; r < NREP; ++r) {
            const float4 p4 = vload4(0, pp + (long)r * S + tk);
            float a = acc[r];
            a += p4.x * v0;
            a += p4.y * v1;
            a += p4.z * v2;
            a += p4.w * v3;
            acc[r] = a;
        }
    }
    for (; tk < S; ++tk) {
        const float v = vp[tk * vstride];
        #pragma unroll
        for (int r = 0; r < NREP; ++r) acc[r] += pp[(long)r * S + tk] * v;
    }
    #pragma unroll
    for (int r = 0; r < NREP; ++r) out[(long)(kvh * NREP + r) * D + d] = acc[r];
}
