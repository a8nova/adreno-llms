// LFM3-1.7B matrix products over Q4_0 weights (and the int8 embedding table), integer dot products.
//
// The activations of a product are first quantized to int8, one scale per block of 32 (`quant_x`, llama.cpp's Q8_0
// rule, which is what these quantization-aware weights were trained for). A block of weights is then 8 dot products
// of 4 bytes: the low nibbles of the 16 weight bytes are weights 0-15 and the high nibbles 16-31, so `w & 0x0f0f0f0f`
// and `(w >> 4) & 0x0f0f0f0f` need no shuffle. Weights are stored q = 0..15 meaning q - 8; the -8 is taken out once
// per block with the activation sum quant_x computes.
//
// Build options: DOT 1 cl_arm_integer_dot_product, 2 cl_khr_integer_dot_product, 0 none (16-bit products)
//                3 cl_khr_integer_dot_product, packed form (Adreno)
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

#if DOT == 3
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#define DOTA(a, b, c) dot_acc_sat_4x8packed_ss_int((a), (b), (c))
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
// One block of 32 activations -> int8, and (scale, scale * 8 * sum of the block)
inline void quant_block(float16 a, float16 c, size_t o, __global uint4* restrict Xq, __global float2* restrict Xs) {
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
    Xq[2 * o] = as_uint4(qa);
    Xq[2 * o + 1] = as_uint4(qc);
    Xs[o] = (float2)(s, s * 8.f * (float)sum);
}
inline float sum16(float16 v) {
    const float8 a = v.lo + v.hi;
    const float4 b = a.lo + a.hi;
    return b.x + b.y + b.z + b.w;
}

// X fp32 [M][ldx] -> Xq int8 [M][KB][32], Xs [M][KB]
__kernel void quant_x(__global const float* restrict X, int ldx, int KB, __global uint4* restrict Xq,
                      __global float2* restrict Xs) {
    const int b = get_global_id(0), m = get_global_id(1);
    if (b >= KB) return;
    __global const float* x = X + (size_t)m * ldx + b * 32;
    quant_block(vload16(0, x), vload16(1, x), (size_t)m * KB + b, Xq, Xs);
}

// The steps between two layers' matrix products in one pass per row (2048 values = 64 lanes x one block of 32):
//   ADD:  R += rms_norm(O) * Wp          (sandwich post-norm and the residual)
//   then: Xq = int8(rms_norm(R) * Wn)    (the next product's pre-norm; Lfm3RMSNorm: w * x * rsqrt(mean(x^2) + eps))
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void norm_quant(__global const float* restrict O, __global const float* restrict Wp, __global float* restrict R,
                __global const float* restrict Wn, __global uint4* restrict Xq, __global float2* restrict Xs, int add,
                int rrow, float eps) {
    __local float red[64];
    const int t = get_local_id(0), m = get_group_id(0);
    __global float* r = R + (size_t)(m + rrow) * 2048 + t * 32;
    float16 r0 = vload16(0, r), r1 = vload16(1, r);
    if (add) {
        __global const float* o = O + (size_t)m * 2048 + t * 32;
        const float16 o0 = vload16(0, o), o1 = vload16(1, o);
        red[t] = sum16(o0 * o0 + o1 * o1);
        barrier(CLK_LOCAL_MEM_FENCE);
        float s = 0.f;
        for (int i = 0; i < 64; i += 16) s += sum16(vload16(0, red + i));
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv = rsqrt(s / 2048.f + eps);
        r0 += vload16(0, Wp + t * 32) * (o0 * inv);
        r1 += vload16(1, Wp + t * 32) * (o1 * inv);
        vstore16(r0, 0, r);
        vstore16(r1, 1, r);
    }
    red[t] = sum16(r0 * r0 + r1 * r1);
    barrier(CLK_LOCAL_MEM_FENCE);
    float s = 0.f;
    for (int i = 0; i < 64; i += 16) s += sum16(vload16(0, red + i));
    const float inv = rsqrt(s / 2048.f + eps);
    quant_block(vload16(0, Wn + t * 32) * (r0 * inv), vload16(1, Wn + t * 32) * (r1 * inv), (size_t)m * 64 + t, Xq, Xs);
}

// MLP gate: H [M][2F] = w1 x | w3 x  ->  int8(silu(w1 x) * w3 x)
__kernel void silu_quant(__global const float* restrict H, int KB, __global uint4* restrict Xq, __global float2* restrict Xs) {
    const int b = get_global_id(0), m = get_global_id(1);
    __global const float* a = H + (size_t)m * KB * 64 + b * 32;
    __global const float* c = a + KB * 32;
    const float16 a0 = vload16(0, a), a1 = vload16(1, a);
    quant_block(a0 / (1.f + exp(-a0)) * vload16(0, c), a1 / (1.f + exp(-a1)) * vload16(1, c), (size_t)m * KB + b, Xq, Xs);
}

// Lfm3ShortConv between its two products: BCx [M][3D] = B | C | x. Bx = B * x goes into a ring of the last 32
// positions; the output is int8(C * sum_j w[c][j] * Bx[p - 6 + j]). Rows of this chunk are read from BCx, not from
// the ring (they are being written in the same pass).
__kernel void conv_quant(__global const float* restrict BCx, __global float* restrict ring, __global const float* restrict w,
                         int p0, __global uint4* restrict Xq, __global float2* restrict Xs) {
    const int b = get_global_id(0), m = get_global_id(1), p = p0 + m, D = 2048;
    __global const float* r = BCx + (size_t)m * 3 * D + b * 32;
    float y[32];
    for (int i = 0; i < 32; i++) {
        const int c = b * 32 + i;
        float s = 0.f;
        for (int j = 0; j < 7; j++) {
            const int q = p - 6 + j, k = q - p0;
            if (q < 0) continue;
            __global const float* z = BCx + (size_t)max(k, 0) * 3 * D + c;
            s += w[c * 7 + j] * (k >= 0 ? z[0] * z[2 * D] : ring[(q & 31) * D + c]);
        }
        y[i] = r[D + i] * s;
    }
    vstore16(vload16(0, r) * vload16(0, r + 2 * D), 0, ring + (p & 31) * D + b * 32);
    vstore16(vload16(1, r) * vload16(1, r + 2 * D), 1, ring + (p & 31) * D + b * 32);
    quant_block(vload16(0, y), vload16(1, y), (size_t)m * 64 + b, Xq, Xs);
}

// Y[m] = E[tok[m]], E int8 [N][D] with one fp16 scale per 16
// TR 1: the table is in the "one lane per row" layout, blocks of 32 as [block][row], see tr_blocks.
__kernel void embed(__global const char* E, __global const half* S, __global const int* tok, __global float* Y, int D) {
    const int d = get_global_id(0), m = get_global_id(1);
#if TR
    const size_t o = (size_t)(d / 32) * VOCAB + tok[m];
    if (d < D) Y[m * D + d] = (float)E[o * 32 + d % 32] * vload_half(o * 2 + d % 32 / 16, S);
#else
    if (d < D) Y[m * D + d] = (float)E[(size_t)tok[m] * D + d] * vload_half((size_t)tok[m] * (D / 16) + d / 16, S);
#endif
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

// ---- Adreno: one lane per row of W. The weights of a block are stored for all rows next to each other, [KB][N]
// instead of [N][KB], so the lanes of a wave read one run of memory. On Adreno 740 to 830 this reaches the speed of
// plain reading; the layout above is 10 times slower there.

// Reorders one tensor of BW-byte blocks; done once while loading.
#ifdef BW
#if BW == 2
typedef ushort blk;
#elif BW == 4
typedef uint blk;
#elif BW == 16
typedef uint4 blk;
#else
typedef uint8 blk;
#endif
__kernel void tr_blocks(__global const blk* restrict A, __global blk* restrict B, int KB) {
    const size_t n = get_global_id(0), b = get_global_id(1), N = get_global_size(0);
    B[b * N + n] = A[n * KB + b];
}
#endif

#ifdef RMT
#define R1(X) X(0)
#define R2(X) R1(X) X(1)
#define R4(X) R2(X) X(2) X(3)
#define R8(X) R4(X) X(4) X(5) X(6) X(7)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define EACH_M CAT(R, RMT)
#define ZERO(m) float a##m = 0.f;
#define STORE(m) if (n < N) Y[yoff + (m) * ldy + n] = a##m;

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void row_q4(__global const uint4* restrict W, __global const half* restrict S, __global const uint4* restrict Xq,
            __global const float2* restrict Xs, __global float* restrict Y, int KB, int N, int ldy, int xoff, int yoff) {
    const int n = get_global_id(0), r = min(n, N - 1);
    EACH_M(ZERO)
    for (int b = 0; b < KB; b++) {
        const size_t o = (size_t)b * N + r;
        const uint4 w = W[o];
        const float s = vload_half(o, S);
        const uint4 lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
#define STEP(m) { const int x = xoff + (m) * KB + b; const float2 xs = Xs[x]; \
        a##m += s * ((float)dot16(hi, Xq[2 * x + 1], dot16(lo, Xq[2 * x], 0)) * xs.x - xs.y); }
        EACH_M(STEP)
#undef STEP
    }
    EACH_M(STORE)
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void row_i8(__global const uint8* restrict W, __global const half* restrict S, __global const uint4* restrict Xq,
            __global const float2* restrict Xs, __global float* restrict Y, int KB, int N, int ldy, int xoff, int yoff) {
    const int n = get_global_id(0), r = min(n, N - 1);
    EACH_M(ZERO)
    for (int b = 0; b < KB; b++) {
        const size_t o = (size_t)b * N + r;
        const uint8 w = W[o];
        const float2 s = vload_half2(o, S);
#define STEP(m) { const int x = xoff + (m) * KB + b; \
        a##m += ((float)dot16(w.lo, Xq[2 * x], 0) * s.x + (float)dot16(w.hi, Xq[2 * x + 1], 0) * s.y) * Xs[x].x; }
        EACH_M(STEP)
#undef STEP
    }
    EACH_M(STORE)
}
#endif
