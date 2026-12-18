// 1-bit (Q1_0) GEMV for Arm Mali, decode (one token) and batched (MB prompt tokens).
//
// Weight layout is the engine's K-major split stream, unchanged (see q1_gemv4 in q1_gemv.cl):
//   bits_t   [U][NT] uint4  128 sign bits per (unit, row), LSB first, bit 1 -> +scale
//   scales_t [U][NT] half   one scale per unit,  U = K / 128
//
// q1_gemv4 unpacks each weight with shift, shift, and, float add, so it is limited by arithmetic.
// Here one instruction yields four weights: (w >> i) & 0x01010101 is bits i, i+8, i+16, i+24 as
// four 0/1 bytes, and the integer dot product adds the four matching activations. For that the
// activations are first turned into integers (q1m_quant), one scale per 128, stored permuted to
// match:  AB 16 -> int16, split in a signed high byte and an unsigned low byte (two dot products),
//         AB  8 -> int8 (one dot product, coarser).
//   dot(unit, x) = s * step * (2 * sum_{bit=1} xi - sum xi)      same identity as q1_gemv4
//
// Compile-time parameters:
//   AB   activation bits, 16 or 8
//   MB   tokens per launch
//   RPL  rows per lane (lane t owns rows t, t+WG, ...): shares the activation loads between rows
//   WG   work-group size
//   WPT  32-bit weight words per turn of the inner loop (1, 2 or 4). The loop is what stops the
//        Mali compiler from hoisting every activation load and spilling registers.
// Needs N >= WG * RPL. GPUs without an accumulating integer dot product use the bit-plane
// kernels at the end.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef USE_FP16
typedef half storage_t;
#define X1(p, i)          vload_half((i), (p))
#define X_STORE(v, p, i)  vstore_half((v), (i), (p))
#else
typedef float storage_t;
#define X1(p, i)          ((p)[(i)])
#define X_STORE(v, p, i)  ((p)[(i)] = (v))
#endif

#if !POP
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#ifdef cl_arm_integer_dot_product_accumulate_int8
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_accumulate_int8 : enable
#define DOTA(a, b, c) arm_dot_acc((a), (b), (c))
#else
#define DOTA(a, b, c) ((c) + arm_dot((a), (b)))
#endif

// One work-group per (unit, token); lane l = (word q, bit i) owns the 4 activations sharing a uint.
// xq [U][MB][AB/8][32] uint, xs [U][MB] = (2 * step, step * sum).
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void q1m_quant(__global const storage_t* restrict x,   // [M][K]
               __global uint* restrict xq, __global float2* restrict xs,
               const int K, const int m_off) {
    const int u = (int)get_group_id(0), m = (int)get_group_id(1), l = (int)get_local_id(0);
    const int U = K >> 7, base = m_off * U + u * MB + m;
    __global const storage_t* p = x + (size_t)(m_off + m) * K + u * 128 + (l >> 3) * 32 + (l & 7);
    const float4 v = (float4)(X1(p, 0), X1(p, 8), X1(p, 16), X1(p, 24));
    const float4 av = fabs(v);
    __local float lm[32];
    __local int ls[32];
    lm[l] = fmax(fmax(av.x, av.y), fmax(av.z, av.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    const float8 m8 = fmax(fmax(vload8(0, lm), vload8(1, lm)), fmax(vload8(2, lm), vload8(3, lm)));
    const float4 m4 = fmax(m8.lo, m8.hi);
    const float mx = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
    const float top = (float)((1 << (AB - 1)) - 1);
    const int4 a = convert_int4_rte(v * (mx > 0.0f ? top / mx : 0.0f));
    __global uint* o = xq + base * (AB * 4) + l;
    const uint4 h = as_uint4(a >> (AB - 8)) & 255u;
    o[0] = h.x | (h.y << 8) | (h.z << 16) | (h.w << 24);
#if AB == 16
    const uint4 w = as_uint4(a) & 255u;
    o[32] = w.x | (w.y << 8) | (w.z << 16) | (w.w << 24);
#endif
    ls[l] = a.x + a.y + a.z + a.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) {
        const int8 s8 = vload8(0, ls) + vload8(1, ls) + vload8(2, ls) + vload8(3, ls);
        const int4 s4 = s8.lo + s8.hi;
        const float step = mx / top;
        xs[base] = (float2)(2.0f * step, step * (float)(s4.x + s4.y + s4.z + s4.w));
    }
}

#define UNR _Pragma("unroll")
#if AB == 16
#define DOT_LO(mk, xl, a) \
    a = DOTA(as_uchar4((mk).x), as_uchar4((xl).x), a); a = DOTA(as_uchar4((mk).y), as_uchar4((xl).y), a); \
    a = DOTA(as_uchar4((mk).z), as_uchar4((xl).z), a); a = DOTA(as_uchar4((mk).w), as_uchar4((xl).w), a);
#else
#define DOT_LO(mk, xl, a)
#endif
#define DOT_HI(mk, xh, a) \
    a = DOTA(as_char4((mk).x), as_char4((xh).x), a); a = DOTA(as_char4((mk).y), as_char4((xh).y), a); \
    a = DOTA(as_char4((mk).z), as_char4((xh).z), a); a = DOTA(as_char4((mk).w), as_char4((xh).w), a);
#define MASKS(w, h) (((uint4)(w) >> (uint4)((h) * 4, (h) * 4 + 1, (h) * 4 + 2, (h) * 4 + 3)) & 0x01010101u)

// out[m_off + m][out_off + n] = row (row_off + n) of a tensor with NT rows, n in [0, N).
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void q1m_gemv(__global const uint4* restrict bits_t,
              __global const half* restrict scales_t,
              __global const uint4* restrict xq,
              __global const float2* restrict xs,
              __global storage_t* restrict out,
              const int N, const int K, const int NT, const int row_off,
              const int out_off, const int m_off) {
    // The last work-group is moved back to end exactly at row N. It recomputes some rows of its
    // neighbour with identical results, and no row index ever needs a bounds check.
    const int r0 = min((int)get_group_id(0) * (WG * RPL), N - WG * RPL) + (int)get_local_id(0);
    const int U = K >> 7;
    __global const uint4* X = xq + m_off * U * AB;
    __global const float2* S = xs + m_off * U;
    float acc[RPL][MB];
    UNR for (int j = 0; j < RPL; ++j) UNR for (int m = 0; m < MB; ++m) acc[j][m] = 0.0f;

    for (int u = 0; u < U; ++u) {
        const size_t wi = (size_t)u * NT + (row_off + r0);
        uint4 b[RPL];
        int hi[RPL][MB];
        uint lo[RPL][MB];
        UNR for (int j = 0; j < RPL; ++j) {
            b[j] = bits_t[wi + j * WG];
            UNR for (int m = 0; m < MB; ++m) { hi[j][m] = 0; lo[j][m] = 0; }
        }
        for (int q = 0; q < 4; q += WPT) {
            UNR for (int v = 0; v < WPT; ++v) UNR for (int h = 0; h < 2; ++h) {
                const int c = (q + v) * 2 + h;
#if MB > 1
                uint4 mk[RPL];
                UNR for (int j = 0; j < RPL; ++j) mk[j] = MASKS(((const uint*)&b[j])[v], h);
#endif
                UNR for (int m = 0; m < MB; ++m) {
                    const uint4 xh = X[(u * MB + m) * AB + c];
#if AB == 16
                    const uint4 xl = X[(u * MB + m) * AB + 8 + c];
#endif
                    UNR for (int j = 0; j < RPL; ++j) {
#if MB > 1
                        DOT_HI(mk[j], xh, hi[j][m]) DOT_LO(mk[j], xl, lo[j][m])
#else
                        const uint4 mk = MASKS(((const uint*)&b[j])[v], h);
                        DOT_HI(mk, xh, hi[j][m]) DOT_LO(mk, xl, lo[j][m])
#endif
                    }
                }
            }
#if WPT == 1
            UNR for (int j = 0; j < RPL; ++j) b[j] = b[j].yzww;
#elif WPT == 2
            UNR for (int j = 0; j < RPL; ++j) b[j] = b[j].zwzw;
#endif
        }
        UNR for (int m = 0; m < MB; ++m) {
            const float2 ss = S[u * MB + m];
            UNR for (int j = 0; j < RPL; ++j) {
#if AB == 16
                const float pos = (float)((hi[j][m] << 8) + (int)lo[j][m]);   // |pos| < 2^23: exact
#else
                const float pos = (float)hi[j][m];
#endif
                acc[j][m] += vload_half(wi + j * WG, scales_t) * (ss.x * pos - ss.y);
            }
        }
    }
    UNR for (int j = 0; j < RPL; ++j) UNR for (int m = 0; m < MB; ++m)
        X_STORE(acc[j][m], out, (size_t)(m_off + m) * N + out_off + r0 + j * WG);
}

#else  // POP: no accumulating integer dot product (Bifrost: Mali-G52, G51, G72, ...)
// The activations are stored as AB bit planes (two's complement, top plane first) and
//   sum_{bit=1} xi = sum_k 2^k popcount(w & plane_k),  the top plane counting negative.
// Uses only core OpenCL. AB 12 is the default: its logits error is already far below fp16 activations.
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void q1m_planes(__global const storage_t* restrict x,   // [M][K]
                __global uint4* restrict xq,            // [M][U][AB]
                __global float2* restrict xs, const int K, const int m_off) {
    const int u = (int)get_group_id(0), l = (int)get_local_id(0);
    const int U = K >> 7, base = m_off * U + u;
    __global const storage_t* p = x + (size_t)m_off * K + u * 128 + l;
    const float4 v = (float4)(X1(p, 0), X1(p, 32), X1(p, 64), X1(p, 96));
    const float4 av = fabs(v);
    __local float lm[32];
    __local int4 la[32];
    lm[l] = fmax(fmax(av.x, av.y), fmax(av.z, av.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    const float8 m8 = fmax(fmax(vload8(0, lm), vload8(1, lm)), fmax(vload8(2, lm), vload8(3, lm)));
    const float4 m4 = fmax(m8.lo, m8.hi);
    const float mx = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
    const float top = (float)((1 << (AB - 1)) - 1);
    la[l] = convert_int4_rte(v * (mx > 0.0f ? top / mx : 0.0f));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < AB) {                                       // lane l gathers plane AB - 1 - l
        uint4 w = (uint4)(0u);
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) w |= ((as_uint4(la[i]) >> (uint)(AB - 1 - l)) & 1u) << (uint)i;
        xq[base * AB + l] = w;
    } else if (l == 31) {
        int4 t = (int4)(0);
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) t += la[i];
        const float step = mx / top;
        xs[base] = (float2)(2.0f * step, step * (float)(t.x + t.y + t.z + t.w));
    }
}
#define UNR _Pragma("unroll")
// WPT here: bit planes per turn of the inner loop (a divisor of AB - 1).
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void q1m_gemv_pop(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
                  __global const uint4* restrict xq, __global const float2* restrict xs,
                  __global storage_t* restrict out,
                  const int N, const int K, const int NT, const int row_off,
                  const int out_off, const int m_off) {
    const int r0 = min((int)get_group_id(0) * (WG * RPL), N - WG * RPL) + (int)get_local_id(0);
    const int U = K >> 7;
    float acc[RPL];
    UNR for (int j = 0; j < RPL; ++j) acc[j] = 0.0f;
    for (int u = 0; u < U; ++u) {
        const size_t wi = (size_t)u * NT + (row_off + r0);
        __global const uint4* X = xq + (m_off * U + u) * AB;
        uint4 b[RPL];
        int pos[RPL];
        const uint4 sign = X[0];
        UNR for (int j = 0; j < RPL; ++j) {
            b[j] = bits_t[wi + j * WG];
            const uint4 c = popcount(b[j] & sign);
            pos[j] = -(int)((c.x + c.y) + (c.z + c.w));
        }
        for (int k = 1; k < AB; k += WPT) {
            UNR for (int v = 0; v < WPT; ++v) {
                const uint4 pl = X[k + v];
                UNR for (int j = 0; j < RPL; ++j) {
                    const uint4 c = popcount(b[j] & pl);
                    pos[j] = (pos[j] << 1) + (int)((c.x + c.y) + (c.z + c.w));
                }
            }
        }
        const float2 ss = xs[m_off * U + u];
        UNR for (int j = 0; j < RPL; ++j)
            acc[j] += vload_half(wi + j * WG, scales_t) * (ss.x * (float)pos[j] - ss.y);
    }
    UNR for (int j = 0; j < RPL; ++j) X_STORE(acc[j], out, (size_t)m_off * N + out_off + r0 + j * WG);
}
#endif
