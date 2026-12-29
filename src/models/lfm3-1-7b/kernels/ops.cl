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

// Next token on the GPU. seen[i] != 0: token i is already in the context, so its logit gets the repetition penalty
// (Hugging Face's rule: divided when positive, multiplied when negative). temp 0: the largest logit. Otherwise an
// exact draw from softmax(logit / temp) over the tokens within `cut` of the largest logit, by the Gumbel-max rule.
// seen[i] == 2: never chosen. The chosen token is marked as seen (ids >= first_special never are: ending the reply is not a repetition).
inline float penal(__global const float* L, __global const uchar* seen, int i, float rep) {
    const float v = L[i];
    return seen[i] ? (seen[i] == 2 ? -INFINITY : v > 0.f ? v / rep : v * rep) : v;
}
inline uint mix32(uint h) {
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
    return h;
}
__kernel __attribute__((reqd_work_group_size(TKW, 1, 1)))
void sample(__global const float* L, int N, __global uchar* seen, float rep, float temp, float cut, uint seed,
            int first_special, __global int* out) {
    __local float bv[TKW];
    __local int bi[TKW];
    const int t = get_local_id(0);
    float best = -INFINITY;
    int bid = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            if (temp <= 0.f) break;
            const float lim = bv[0] - cut;
            best = -INFINITY;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int i = t; i < N; i += TKW) {
                const float v = penal(L, seen, i, rep);
                if (v < lim) continue;
                const float u = ((float)(mix32(mix32((uint)i * 0x9e3779b9u) ^ seed) >> 8) + 0.5f) * (1.f / 16777216.f);
                const float g = v / temp - log(-log(u));
                if (g > best) { best = g; bid = i; }
            }
        } else {
            for (int i = t; i < N; i += TKW) {
                const float v = penal(L, seen, i, rep);
                if (v > best) { best = v; bid = i; }
            }
        }
        bv[t] = best;
        bi[t] = bid;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = TKW / 2; s > 0; s >>= 1) {
            if (t < s && (bv[t + s] > bv[t] || (bv[t + s] == bv[t] && bi[t + s] < bi[t]))) {
                bv[t] = bv[t + s];
                bi[t] = bi[t + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (t == 0) {
        out[0] = bi[0];
        if (bi[0] < first_special) seen[bi[0]] = 1;
    }
}
