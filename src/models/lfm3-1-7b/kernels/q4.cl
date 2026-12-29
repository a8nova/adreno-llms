// LFM3-1.7B matrix products over Q4_0 weights (and the int8 embedding table), integer dot products.
//
// The activations of a product are first quantized to int8, one scale per block of 32 (`quant_x`, llama.cpp's Q8_0
// rule, which is what these quantization-aware weights were trained for). A block of weights is then 8 dot products
// of 4 bytes: the low nibbles of the 16 weight bytes are weights 0-15 and the high nibbles 16-31, so `w & 0x0f0f0f0f`
// and `(w >> 4) & 0x0f0f0f0f` need no shuffle. Weights are stored q = 0..15 meaning q - 8; the -8 is taken out once
// per block with the activation sum quant_x computes.
//
// Build options: DOT 1 cl_arm_integer_dot_product, 2 cl_khr_integer_dot_product, 0 none (16-bit products)
//   mm programs: WG work-group size, LPR lanes per row group, RPL rows per lane group, MT rows of X per call
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#if DOT == 1
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#ifdef cl_arm_integer_dot_product_accumulate_int8
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_accumulate_int8 : enable
#define DOTA(a, b, c) arm_dot_acc(as_char4(a), as_char4(b), (c))
#else
#define DOTA(a, b, c) ((c) + arm_dot(as_char4(a), as_char4(b)))
#endif
#elif DOT == 2
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#define DOTA(a, b, c) ((c) + dot(as_char4(a), as_char4(b)))
#endif

#if DOT
inline int dot16(uint4 a, uint4 b, int c) {
    c = DOTA(a.x, b.x, c); c = DOTA(a.y, b.y, c); c = DOTA(a.z, b.z, c); c = DOTA(a.w, b.w, c);
    return c;
}
#else
// |sum of 8 products| <= 8 * 128 * 128 fits int; pairs are added in int
inline int dot16(uint4 a, uint4 b, int c) {
    const short16 p = convert_short16(as_char16(a)) * convert_short16(as_char16(b));
    const int8 s = convert_int8(p.lo) + convert_int8(p.hi);
    const int4 t = s.lo + s.hi;
    return c + t.x + t.y + t.z + t.w;
}
#endif

#ifdef MISC
// X fp32 [M][ldx] -> Xq int8 [M][KB][32], Xs [M][KB] = (scale, scale * 8 * sum of the block)
__kernel void quant_x(__global const float* restrict X, int ldx, int KB, __global uint4* restrict Xq,
                      __global float2* restrict Xs) {
    const int b = get_global_id(0), m = get_global_id(1);
    if (b >= KB) return;
    __global const float* x = X + (size_t)m * ldx + b * 32;
    const float16 a = vload16(0, x), c = vload16(1, x);
    const float16 v = fmax(fabs(a), fabs(c));
    const float8 v8 = fmax(v.lo, v.hi);
    const float4 v4 = fmax(v8.lo, v8.hi);
    const float mx = fmax(fmax(v4.x, v4.y), fmax(v4.z, v4.w));
    const float s = mx / 127.f, inv = mx > 0.f ? 127.f / mx : 0.f;
    const char16 qa = convert_char16_sat_rte(a * inv), qc = convert_char16_sat_rte(c * inv);
    const short16 t = convert_short16(qa) + convert_short16(qc);
    const short8 t8 = t.lo + t.hi;
    const short4 t4 = t8.lo + t8.hi;
    const int sum = (int)t4.x + t4.y + t4.z + t4.w;
    const size_t o = (size_t)m * KB + b;
    Xq[2 * o] = as_uint4(qa);
    Xq[2 * o + 1] = as_uint4(qc);
    Xs[o] = (float2)(s, s * 8.f * (float)sum);
}

// Y[m] = E[tok[m]], E int8 [N][D] with one fp16 scale per 16
__kernel void embed(__global const char* E, __global const half* S, __global const int* tok, __global float* Y, int D) {
    const int d = get_global_id(0), m = get_global_id(1);
    if (d < D) Y[m * D + d] = (float)E[(size_t)tok[m] * D + d] * vload_half((size_t)tok[m] * (D / 16) + d / 16, S);
}
#endif

#ifdef MT
// Every lane group (LPR lanes) owns RPL rows of W and all MT rows of X; its lanes take turns over the blocks, and one
// barrier adds their partial sums. Y[m][n], n = row of W.
#define REDUCE_AND_STORE                                                                                    \
    if (LPR == 1) {                                                                                         \
        for (int r = 0; r < RPL; r++)                                                                       \
            for (int m = 0; m < MT; m++)                                                                    \
                if (row0 + r < N) Y[yoff + m * ldy + row0 + r] = acc[r][m];                                 \
        return;                                                                                             \
    }                                                                                                       \
    for (int r = 0; r < RPL; r++)                                                                           \
        for (int m = 0; m < MT; m++) red[(r * MT + m) * WG + lid] = acc[r][m];                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
    for (int i = lane; i < RPL * MT; i += LPR) {                                                            \
        float t = 0.f;                                                                                      \
        for (int l = 0; l < LPR; l++) t += red[i * WG + grp * LPR + l];                                     \
        const int n = row0 + i / MT;                                                                        \
        if (n < N) Y[yoff + (i % MT) * ldy + n] = t;                                                        \
    }

#define ROWS                                                                                                \
    const int lid = get_local_id(0), lane = lid % LPR, grp = lid / LPR;                                     \
    const int row0 = (((int)get_group_id(0) + (int)get_group_id(1) * gx) * (WG / LPR) + grp) * RPL;         \
    __local float red[LPR == 1 ? 1 : WG * RPL * MT];                                                        \
    float acc[RPL][MT];                                                                                     \
    size_t ro[RPL];                                                                                         \
    for (int r = 0; r < RPL; r++) {                                                                         \
        ro[r] = (size_t)min(row0 + r, N - 1) * KB;                                                          \
        for (int m = 0; m < MT; m++) acc[r][m] = 0.f;                                                       \
    }

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mm_q4(__global const uint4* restrict W, __global const half* restrict S, __global const uint4* restrict Xq,
           __global const float2* restrict Xs, __global float* restrict Y, int KB, int N, int ldy, int gx, int xoff,
           int yoff) {
    ROWS
    Xq += 2 * xoff;
    Xs += xoff;
    for (int b = lane; b < KB; b += LPR) {
        uint4 xl[MT], xh[MT];
        float2 xs[MT];
        for (int m = 0; m < MT; m++) {
            const int o = m * KB + b;
            xl[m] = Xq[2 * o];
            xh[m] = Xq[2 * o + 1];
            xs[m] = Xs[o];
        }
        for (int r = 0; r < RPL; r++) {
            const uint4 w = W[ro[r] + b];
            const float s = vload_half(ro[r] + b, S);
            const uint4 lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
            for (int m = 0; m < MT; m++) {
                const int d = dot16(hi, xh[m], dot16(lo, xl[m], 0));
                acc[r][m] = fma(fma((float)d, xs[m].x, -xs[m].y), s, acc[r][m]);
            }
        }
    }
    REDUCE_AND_STORE
}

// Same product over the int8 table: 32 bytes per block, scales per 16 weights
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mm_i8(__global const uint4* restrict W, __global const half* restrict S, __global const uint4* restrict Xq,
           __global const float2* restrict Xs, __global float* restrict Y, int KB, int N, int ldy, int gx, int xoff,
           int yoff) {
    ROWS
    Xq += 2 * xoff;
    Xs += xoff;
    for (int b = lane; b < KB; b += LPR) {
        uint4 xl[MT], xh[MT];
        float xs[MT];
        for (int m = 0; m < MT; m++) {
            const int o = m * KB + b;
            xl[m] = Xq[2 * o];
            xh[m] = Xq[2 * o + 1];
            xs[m] = Xs[o].x;
        }
        for (int r = 0; r < RPL; r++) {
            const uint8 w = vload8(ro[r] + b, (__global const uint*)W);
            const float2 s = vload_half2(ro[r] + b, S);
            for (int m = 0; m < MT; m++)
                acc[r][m] = fma((float)dot16(w.lo, xl[m], 0) * s.x + (float)dot16(w.hi, xh[m], 0) * s.y, xs[m], acc[r][m]);
        }
    }
    REDUCE_AND_STORE
}
#endif
