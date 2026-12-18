// Forward-pass kernels for Arm Mali (everything except the 1-bit GEMV, which is q1_gemv_mali.cl).
// Used only by src/layers/mali.cpp; every other GPU keeps the kernels it had.
//
// What is different from the generic kernels, and why:
//   * Norm, residual add, rope, KV append and softmax are fused into their neighbours: half the
//     launches per layer. A launch costs a budget Mali tens of microseconds even when the kernel
//     itself is tiny.
//   * Every kernel takes M tokens, so reading a prompt and writing a reply are one code path.
//   * Positions are plain kernel arguments, never read from a buffer the host still has to fill.
//   * The KV cache is fp16 (half the memory of the generic path). Activations stay fp32.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define RWG 64
// x[m] += add[m] (if has_add), then out[m] = w * x / rms(x).  One work-group per token.
__kernel __attribute__((reqd_work_group_size(RWG, 1, 1)))
void mali_add_rms(__global float* restrict x, __global const float* restrict add,
                      __global const float* restrict w, __global float* restrict out,
                      const int K, const float eps, const int has_add) {
    const int m = (int)get_group_id(0), l = (int)get_local_id(0), K4 = K >> 2;
    __global float* xr = x + (size_t)m * K;
    __local float part[RWG];
    float acc = 0.0f;
    for (int c = l; c < K4; c += RWG) {
        float4 v = vload4(c, xr);
        if (has_add) { v += vload4((size_t)m * K4 + c, add); vstore4(v, c, xr); }
        acc += dot(v, v);
    }
    part[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float16 s = vload16(0, part) + vload16(1, part) + vload16(2, part) + vload16(3, part);
    const float8 s8 = s.lo + s.hi;
    const float4 s4 = s8.lo + s8.hi;
    const float inv = 1.0f / sqrt((s4.x + s4.y + s4.z + s4.w) / (float)K + eps);
    for (int c = l; c < K4; c += RWG) vstore4(vload4(c, xr) * inv * vload4(c, w), (size_t)m * K4 + c, out);
}

// One work-group per (token, head): RMS-normalise the head, rotate it, and
//   heads [0, NH)      write q back in place,
//   heads [NH, NH+KH)  append k and the matching v to the fp16 cache at row pos0 + m.
// qkv is [M][(NH + 2 KH) D]. head_dim is 128 (checked on the host).
#define HD4 32
// Both caches are [kv head][rows][D] in fp16, so a head's rows are contiguous. Within a head, V is
// plain (t, d), because mali_attn_out spreads d over the lanes. K is stored 16 rows at a time with d
// outermost, because mali_scores spreads the rows over the lanes: the 16 lanes that run together then
// read 128 neighbouring bytes instead of 16 different cache lines.
#define KAT(t, d) (((size_t)((t) >> 4) * HD4 + (d)) * 16 + ((t) & 15))
__kernel __attribute__((reqd_work_group_size(HD4, 1, 1)))
void mali_qk_append(__global float* restrict qkv, __global const float* restrict qw,
                    __global const float* restrict kw, __global const float* restrict cs,
                    __global const float* restrict sn, __global half* restrict kc,
                    __global half* restrict vc, const int NH, const int KH, const float eps,
                    const int pos0, const int rows) {
    const int g = (int)get_group_id(0), l = (int)get_local_id(0);
    const int H = NH + KH, m = g / H, h = g % H, D = HD4 * 4;
    const size_t row = (size_t)m * (NH + 2 * KH) * D;
    __global float* p = qkv + row + h * D;
    __global const float* w = h < NH ? qw : kw;
    __local float part[HD4];
    const float4 a = vload4(l, p), b = vload4(l ^ (HD4 / 2), p);
    part[l] = dot(a, a);
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);   // everyone has read p before it is rewritten
    const float16 s = vload16(0, part) + vload16(1, part);
    const float8 s8 = s.lo + s.hi;
    const float4 s4 = s8.lo + s8.hi;
    const float inv = 1.0f / sqrt((s4.x + s4.y + s4.z + s4.w) / (float)D + eps);
    const float4 an = a * inv * vload4(l, w), bn = b * inv * vload4(l ^ (HD4 / 2), w);
    const int t = l & (HD4 / 2 - 1);
    const size_t rp = (size_t)(pos0 + m) * HD4 + t;
    const float4 c = vload4(rp, cs), sv = vload4(rp, sn);
    const float4 o = l < HD4 / 2 ? an * c - bn * sv : an * c + bn * sv;
    if (h < NH) {
        vstore4(o, l, p);
    } else {
        const size_t t = pos0 + m, head = (size_t)(h - NH) * rows * HD4;
        vstore_half4(o, head + KAT(t, l), kc);
        vstore_half4(vload4(l, p + KH * D), head + t * HD4 + l, vc);
    }
}

// GR = query heads per key/value head. The heads of one group are worked on together, so the cache
// rows, which are too big for the GPU's own cache, are read from memory once and not GR times. In a
// long chat those reads are most of the attention time.
#ifndef GR
#define GR 2
#endif

#define SWG 128   // lanes per head group in mali_scores
#define CH 4      // blocks of rows worked on at once in mali_attn_out

static inline float lmax(__local const float* p, const int n) {
    float4 r = vload4(0, p);
    for (int i = 1; i < n / 4; ++i) r = fmax(r, vload4(i, p));
    return fmax(fmax(r.x, r.y), fmax(r.z, r.w));
}
static inline float lsum(__local const float* p, const int n) {
    float4 r = vload4(0, p);
    for (int i = 1; i < n / 4; ++i) r += vload4(i, p);
    return r.x + r.y + r.z + r.w;
}

// One work-group per (token, kv head): q.k / sqrt(D) over the rows this token may see
// (0 .. pos0+m), then softmax. scores[m][h][smax].
__kernel __attribute__((reqd_work_group_size(SWG, 1, 1)))
void mali_scores(__global const float* restrict qkv, __global const half* restrict kc,
                 __global float* restrict scores, const int NH, const int KH, const int pos0,
                 const int smax, const float scale, const int rows) {
    const int g = (int)get_group_id(0), l = (int)get_local_id(0);
    const int m = g / KH, kvh = g % KH, S = pos0 + m + 1;
    __global const float4* q = (__global const float4*)(qkv + ((size_t)m * (NH + 2 * KH) + kvh * GR) * (HD4 * 4));
    __global float* sc = scores + ((size_t)m * NH + kvh * GR) * smax;
    __local float part[SWG];
    __global const half4* k = (__global const half4*)kc + (size_t)kvh * rows * HD4;
    float mx[GR];
    for (int i = 0; i < GR; ++i) mx[i] = -3.402823466e+38f;
    for (int t = l; t < S; t += SWG) {
        __global const half4* k0 = k + KAT(t, 0);
        float4 acc[GR];
        for (int i = 0; i < GR; ++i) acc[i] = (float4)(0.0f);
        #pragma unroll 2
        for (int d = 0; d < HD4; ++d) {
            const float4 a = convert_float4(k0[d * 16]);
            #pragma unroll
            for (int i = 0; i < GR; ++i) acc[i] += q[i * HD4 + d] * a;
        }
        #pragma unroll
        for (int i = 0; i < GR; ++i) {
            const float v = (acc[i].x + acc[i].y + acc[i].z + acc[i].w) * scale;
            sc[(size_t)i * smax + t] = v;
            mx[i] = fmax(mx[i], v);
        }
    }
    for (int i = 0; i < GR; ++i) {
        __global float* si = sc + (size_t)i * smax;
        part[l] = mx[i];
        barrier(CLK_LOCAL_MEM_FENCE);
        const float top = lmax(part, SWG);
        barrier(CLK_LOCAL_MEM_FENCE);
        float sum = 0.0f;
        for (int r = l; r < S; r += SWG) { const float e = exp(si[r] - top); si[r] = e; sum += e; }
        part[l] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv = 1.0f / lsum(part, SWG);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = l; r < S; r += SWG) si[r] *= inv;
    }
}

// Attention output [M][NH D]. One work-group per (token, kv head): lane (c, d) sums 4 of the 128
// values of its GR heads over every CH-th block of 4 rows, then the CH parts are added up. With one
// part the GPU mostly waited for memory.
__kernel __attribute__((reqd_work_group_size(HD4 * CH, 1, 1)))
void mali_attn_out(__global const float* restrict scores, __global const half* restrict vc,
                       __global float* restrict out, const int NH, const int KH, const int pos0,
                       const int smax, const int rows) {
    const int g = (int)get_group_id(0), l = (int)get_local_id(0), d = l % HD4, c = l / HD4;
    const int m = g / KH, kvh = g % KH, S = pos0 + m + 1;
    __global const float* sc = scores + ((size_t)m * NH + kvh * GR) * smax;
    __local float4 part[GR][CH][HD4];
    float4 acc[GR];
    for (int i = 0; i < GR; ++i) acc[i] = (float4)(0.0f);
    __global const half4* vb = (__global const half4*)vc + (size_t)kvh * rows * HD4 + d;
    int t = 4 * c;
    for (; t + 4 <= S; t += 4 * CH) {
        __global const half4* v = vb + (size_t)t * HD4;
        const float4 v0 = convert_float4(v[0]), v1 = convert_float4(v[HD4]);
        const float4 v2 = convert_float4(v[2 * HD4]), v3 = convert_float4(v[3 * HD4]);
        #pragma unroll
        for (int i = 0; i < GR; ++i) {
            const float4 w = vload4(0, sc + (size_t)i * smax + t);
            acc[i] = acc[i] + w.x * v0 + w.y * v1 + w.z * v2 + w.w * v3;
        }
    }
    for (; t < S; ++t) {   // the last, incomplete block: only one part has it (t + 4 > S)
        const float4 x = convert_float4(vb[(size_t)t * HD4]);
        #pragma unroll
        for (int i = 0; i < GR; ++i) acc[i] += sc[(size_t)i * smax + t] * x;
    }
    #pragma unroll
    for (int i = 0; i < GR; ++i) part[i][c][d] = acc[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c == 0)
        for (int i = 0; i < GR; ++i) {
            float4 r = part[i][0][d];
            for (int j = 1; j < CH; ++j) r += part[i][j][d];
            vstore4(r, ((size_t)m * NH + kvh * GR + i) * HD4 + d, out);
        }
}

// out[M][FF] = silu(gate) * up;  gu = [M][2 FF].
__kernel void mali_swiglu(__global const float* restrict gu, __global float* restrict out,
                              const int FF) {
    const int c = (int)get_global_id(0), m = (int)get_global_id(1), F4 = FF >> 2;
    const size_t r = (size_t)m * 2 * F4;
    const float4 g = vload4(r + c, gu), u = vload4(r + F4 + c, gu);
    vstore4(g * (1.0f / (1.0f + exp(-g))) * u, (size_t)m * F4 + c, out);
}

// Embedding rows of M tokens: x[m][i] = +-scale.
__kernel void mali_gather(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
                          __global float* restrict x, __global const int* restrict tokens,
                          const int V, const int K) {
    const int c = (int)get_global_id(0), m = (int)get_global_id(1);   // 4 values per item
    const size_t at = (size_t)(c >> 5) * V + tokens[m];
    const uint w = ((__global const uint*)(bits_t + at))[(c >> 3) & 3] >> ((c & 7) * 4);
    const float s = vload_half(at, scales_t);
    vstore4(select((float4)(-s), (float4)(s), ((int4)(w) & (int4)(1, 2, 4, 8)) != 0), (size_t)m * (K >> 2) + c, x);
}

#define AWG 256
// Index of the largest logit; the lowest index wins a tie.
__kernel __attribute__((reqd_work_group_size(AWG, 1, 1)))
void mali_argmax(__global const float* restrict logits, __global int* restrict out, const int N) {
    const int l = (int)get_local_id(0);
    __local float best[AWG];
    __local int at[AWG];
    float b = -3.402823466e+38f;
    int bi = 0;
    for (int i = l; i < N; i += AWG) { const float v = logits[i]; if (v > b) { b = v; bi = i; } }
    best[l] = b; at[l] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) {
        for (int i = 1; i < AWG; ++i) if (best[i] > b || (best[i] == b && at[i] < bi)) { b = best[i]; bi = at[i]; }
        out[0] = bi;
    }
}
