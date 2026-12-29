// LFM3-1.7B OpenCL kernels other than the matrix products (q4.cl). fp32 activations and accumulation.
// From nnopt's LFM3-1.7B port (nnopt-dev/LFM3-1.7B-DFlash2-OpenCL, LFM Open License v1.0).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define WG 64

static inline float group_sum64(__local float* red, float v) {
    int t = get_local_id(0);
    red[t] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

static inline float group_max64(__local float* red, float v) {
    int t = get_local_id(0);
    red[t] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (t < s) red[t] = fmax(red[t], red[t + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

// modeling_lfm3.py:61-66 Lfm3RMSNorm: weight * (x * rsqrt(mean(x^2) + eps)), in fp32
// one work-group per row; Y = norm(X) * W, or with add: R += norm(X) * W (sandwich post-norm + residual)
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void rmsnorm(__global const float* X, __global const float* W, __global float* Y, int D, int ldx, int ldy,
             float eps, int add) {
    __local float red[WG];
    int row = get_group_id(0);
    int t = get_local_id(0);
    __global const float* x = X + row * ldx;
    float s = 0.f;
    for (int d = t; d < D; d += WG) s += x[d] * x[d];
    s = group_sum64(red, s);
    float inv = rsqrt(s / (float)D + eps);
    __global float* y = Y + row * ldy;
    for (int d = t; d < D; d += WG) {
        float v = W[d] * (x[d] * inv);
        if (add) y[d] += v; else y[d] = v;
    }
}

// Per-head RMSNorm (q_norm / k_norm, over 128 dims) then RoPE with rotate_half (modeling_lfm3.py:160-164,204-211),
// inv_freq[i] = theta^(-2i/128) for i < n_ang, 0 beyond (zero-tail partial rotary, :105-111).
// QKV row: q [nq*128] | k [nkv*128] | v [nkv*128] | ...; one work-group (64) per (token, head) for q and k heads.
// q heads are written back in place, k and v go to the caches Kc/Vc [nkv][maxpos][128] at position p0 + m.
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void qk_norm_rope(__global float* QKV, int ld, __global const float* qw, __global const float* kw,
                  int nq, int nkv, int p0, int n_ang, float theta, float eps,
                  __global float* Kc, __global float* Vc, int maxpos, int il) {
    __local float red[WG];
    int h = get_group_id(0);
    int m = get_group_id(1);
    int t = get_local_id(0);
    int pos = p0 + m;
    bool isq = h < nq;
    // il = 0: rotate_half pairs (t, t + 64) (target); il = 1: interleaved pairs (2t, 2t + 1) (drafter)
    const int ia = il ? 2 * t : t, ib = il ? 2 * t + 1 : t + 64;
    __global float* v = QKV + m * ld + h * 128;
    float a = v[ia], b = v[ib];
    float s = group_sum64(red, a * a + b * b);
    float inv = rsqrt(s / 128.f + eps);
    __global const float* w = isq ? qw : kw;
    a = w[ia] * (a * inv);
    b = w[ib] * (b * inv);
    float c = 1.f, sn = 0.f;
    if (t < n_ang) {
        float inv_freq = 1.0f / pow(theta, (float)(2 * t) / 128.f);
        float f = (float)pos * inv_freq;
        c = cos(f);
        sn = sin(f);
    }
    float o1 = a * c - b * sn;
    float o2 = b * c + a * sn;
    if (isq) {
        v[ia] = o1;
        v[ib] = o2;
    } else {
        int kh = h - nq;
        __global float* kd = Kc + ((size_t)kh * maxpos + pos) * 128;
        kd[ia] = o1;
        kd[ib] = o2;
        __global const float* vs = QKV + m * ld + (nq + nkv + kh) * 128;
        __global float* vd = Vc + ((size_t)kh * maxpos + pos) * 128;
        vd[t] = vs[t];
        vd[t + 64] = vs[t + 64];
    }
}

#define MAXCTX 4096
// Causal GQA attention for token m at position p0 + m over cache positions [lo, p], lo = p - window + 1 for
// sliding layers (window 0: full). Softmax in fp32 with the row max subtracted. Output multiplied by
// sigmoid(gate[m, h]) (modeling_lfm3.py:270-271). One work-group per (head, token).
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void attention(__global const float* QKV, int ld, int nq, int nkv, int gate_off,
               __global const float* Kc, __global const float* Vc, int maxpos,
               __global float* O, int ldo, int p0, int window, int nkeys) {
    __local float red[WG];
    __local float q[128];
    __local float sc[MAXCTX];
    int h = get_group_id(0);
    int m = get_group_id(1);
    int t = get_local_id(0);
    int p = p0 + m;
    int lo = window > 0 ? max(0, p - window + 1) : 0;
    int n = p - lo + 1;
    if (nkeys > 0) { lo = 0; n = nkeys; } // drafter block: every row sees all keys 0 .. nkeys-1
    int kh = h / (nq / nkv);
    const float scale = 0.08838834764831845f; // 128^-0.5
    __global const float* qs = QKV + m * ld + h * 128;
    q[t] = qs[t] * scale;
    q[t + 64] = qs[t + 64] * scale;
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const float* K = Kc + ((size_t)kh * maxpos + lo) * 128;
    __global const float* V = Vc + ((size_t)kh * maxpos + lo) * 128;
    float mx = -1e30f;
    for (int j = t; j < n; j += WG) {
        __global const float4* kr = (__global const float4*)(K + j * 128);
        __local const float4* q4 = (__local const float4*)q;
        float s = 0.f;
        for (int d = 0; d < 32; d++) s += dot(q4[d], kr[d]);
        sc[j] = s;
        mx = fmax(mx, s);
    }
    mx = group_max64(red, mx);
    float sum = 0.f;
    for (int j = t; j < n; j += WG) {
        float e = exp(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = group_sum64(red, sum); // includes the barrier that publishes sc[]
    float a0 = 0.f, a1 = 0.f;
    for (int j = 0; j < n; j++) {
        float pj = sc[j];
        a0 += pj * V[j * 128 + t];
        a1 += pj * V[j * 128 + t + 64];
    }
    float g = 1.f;
    if (gate_off >= 0) {
        g = QKV[m * ld + gate_off + h];
        g = 1.f / (1.f + exp(-g));
    }
    float f = g / sum;
    O[m * ldo + h * 128 + t] = a0 * f;
    O[m * ldo + h * 128 + t + 64] = a1 * f;
}

// Lfm3ShortConv (modeling_lfm3.py:371-422): BCx = in_proj(x) chunked B | C | x; Bx = B * x goes into a ring of the
// last 32 positions per layer (rollback after rejected draft tokens is free: positions index the ring).
__kernel void conv_write(__global const float* BCx, int D, __global float* ring, int p0) {
    int c = get_global_id(0);
    int m = get_global_id(1);
    if (c >= D) return;
    __global const float* r = BCx + m * 3 * D;
    ring[((p0 + m) & 31) * D + c] = r[c] * r[2 * D + c];
}

// y = C * causal depthwise conv width 7 over Bx (no bias): out[t] = sum_j w[c][j] * Bx[t - 6 + j]
__kernel void conv_out(__global const float* BCx, int D, __global const float* ring, __global const float* w,
                       __global float* Y, int p0) {
    int c = get_global_id(0);
    int m = get_global_id(1);
    if (c >= D) return;
    int p = p0 + m;
    float s = 0.f;
    for (int j = 0; j < 7; j++) {
        int q = p - 6 + j;
        if (q >= 0) s += w[c * 7 + j] * ring[(q & 31) * D + c];
    }
    Y[m * D + c] = BCx[m * 3 * D + D + c] * s;
}

// H [M, 2F] = w1 x | w3 x  ->  G [M, F] = silu(w1 x) * w3 x
__kernel void silu_mul(__global const float* H, __global float* G, int F) {
    int i = get_global_id(0);
    int m = get_global_id(1);
    if (i >= F) return;
    float a = H[m * 2 * F + i];
    float b = H[m * 2 * F + F + i];
    G[m * F + i] = a / (1.f + exp(-a)) * b;
}

// Top-K per row of fp32 logits [rows, N]: K passes of an argmax that skips the ids already taken, ties to the
// lowest id (greedy decoding's rule). One work-group of 256 per row.
#define TKW 256
__kernel __attribute__((reqd_work_group_size(TKW, 1, 1)))
void topk(__global const float* L, int N, int ldl, int K, __global int* ids, __global float* vals, int ldo) {
    __local float bv[TKW];
    __local int bi[TKW];
    __local int taken[32];
    int row = get_group_id(0);
    int t = get_local_id(0);
    __global const float* l = L + (size_t)row * ldl;
    for (int k = 0; k < K; k++) {
        float best = -INFINITY;
        int bid = 0x7fffffff;
        for (int i = t; i < N; i += TKW) {
            float v = l[i];
            bool skip = false;
            for (int q = 0; q < k; q++) skip |= (taken[q] == i);
            if (!skip && (v > best || (v == best && i < bid))) { best = v; bid = i; }
        }
        bv[t] = best;
        bi[t] = bid;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = TKW / 2; s > 0; s >>= 1) {
            if (t < s) {
                float v2 = bv[t + s];
                int i2 = bi[t + s];
                if (v2 > bv[t] || (v2 == bv[t] && i2 < bi[t])) { bv[t] = v2; bi[t] = i2; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (t == 0) {
            taken[k] = bi[0];
            ids[row * ldo + k] = bi[0];
            if (vals) vals[row * ldo + k] = bv[0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
