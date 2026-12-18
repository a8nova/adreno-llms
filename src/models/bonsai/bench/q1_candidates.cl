// Candidate 1-bit GEMV shapes that are only benchmarked (bench/bench_q1_gemv.cpp), not shipped.
// Same arguments and layout as q1m_gemv in kernels/q1_gemv_mali.cl, but reading x directly
// (METHOD 1, 2), the prebuilt table (3), or int8 activations (4, 5).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#if LF32
typedef float lut_t;
#define LL(p, i) ((p)[(i)])
#else
typedef half lut_t;
#define LL(p, i) vload_half((i), (p))
#endif
#ifndef PL
#define PL 8
#endif
#define ARGS const int N, const int K, const int NT, const int row_off, const int out_off, const int M
#define SETUP \
    const int t = (int)get_local_id(0); \
    const int r0 = (int)get_group_id(0) * (WG * RPL) + t; \
    const int U = K >> 7; \
    float acc[RPL]; int rows[RPL]; \
    _Pragma("unroll") for (int j = 0; j < RPL; ++j) { acc[j] = 0.0f; rows[j] = min(r0 + j * WG, N - 1) + row_off; }
#define FINISH \
    _Pragma("unroll") for (int j = 0; j < RPL; ++j) if (r0 + j * WG < N) out[out_off + r0 + j * WG] = acc[j];
#define LOADW \
    uint4 b[RPL]; float s[RPL]; \
    _Pragma("unroll") for (int j = 0; j < RPL; ++j) { const size_t wi = (size_t)u * NT + rows[j]; b[j] = bits_t[wi]; s[j] = vload_half(wi, scales_t); }

#if METHOD == 1
// Sign flip in fp32: x ^ (inverted weight bit << 31).
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const float* restrict x, __global float* restrict out, ARGS) {
    SETUP
    for (int u = 0; u < U; ++u) {
        LOADW
        float4 p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) { p[j] = (float4)(0.0f); b[j] = ~b[j]; }
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint4 xv = as_uint4(vload4(u * 32 + q * 8 + g, x));
                #pragma unroll
                for (int j = 0; j < RPL; ++j)
                    p[j] += as_float4(xv ^ (((uint4)(((const uint*)&b[j])[q]) << (uint4)(31 - 4 * g, 30 - 4 * g, 29 - 4 * g, 28 - 4 * g)) & 0x80000000u));
            }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) acc[j] += s[j] * (p[j].x + p[j].y + p[j].z + p[j].w);
    }
    FINISH
}
#elif METHOD == 2
// Sign flip in fp16, half8 partial sums over 128 weights, then fp32.
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const float* restrict x, __global float* restrict out, ARGS) {
    SETUP
    for (int u = 0; u < U; ++u) {
        LOADW
        half8 p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) { p[j] = (half8)(0.0h); b[j] = ~b[j]; }
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const ushort8 xa = as_ushort8(convert_half8(vload8(u * 16 + h * 2, x)));
            const ushort8 xb = as_ushort8(convert_half8(vload8(u * 16 + h * 2 + 1, x)));
            #pragma unroll
            for (int j = 0; j < RPL; ++j) {
                const ushort8 w = (ushort8)(((const ushort*)&b[j])[h]);
                p[j] += as_half8(xa ^ ((w << (ushort8)(15, 14, 13, 12, 11, 10, 9, 8)) & (ushort8)0x8000));
                p[j] += as_half8(xb ^ ((w << (ushort8)(7, 6, 5, 4, 3, 2, 1, 0)) & (ushort8)0x8000));
            }
        }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) {
            const float4 f = convert_float4(p[j].lo) + convert_float4(p[j].hi);
            acc[j] += s[j] * (f.x + f.y + f.z + f.w);
        }
    }
    FINISH
}
#elif METHOD == 3
// Table held across the 16 lanes of a warp, looked up with a sub-group shuffle.
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const float* restrict lut, __global float* restrict out, ARGS) {
    SETUP
    const uint lane = get_sub_group_local_id();
    for (int u = 0; u < U; ++u) {
        LOADW
        float p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) p[j] = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const float e = lut[(size_t)(u * 32 + q * 8 + g) * 16 + lane];
                #pragma unroll
                for (int j = 0; j < RPL; ++j)
                    p[j] += sub_group_shuffle(e, (((const uint*)&b[j])[q] >> (4 * g)) & 15u);
            }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) acc[j] += s[j] * p[j];
    }
    FINISH
}
#elif METHOD == 4
// int8 activations (one fp32 scale per 128), nibble -> 0/1 bytes, integer dot product.
// xq: per unit 128 chars + (float scale, float sum) in xs.
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_accumulate_int8 : enable
#ifdef cl_arm_integer_dot_product_accumulate_int8
#define DOTA(a, b, c) arm_dot_acc((a), (b), (c))
#else
#define DOTA(a, b, c) ((c) + arm_dot((a), (b)))
#endif
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const char4* restrict xq, __global float* restrict out, ARGS,
          __global const float2* restrict xs) {
    SETUP
    for (int u = 0; u < U; ++u) {
        LOADW
        int p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) p[j] = 0;
        const float2 ss = xs[u];
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const char4 xv = xq[u * 32 + q * 8 + g];
                #pragma unroll
                for (int j = 0; j < RPL; ++j) {
                    const uint nb = (((const uint*)&b[j])[q] >> (4 * g)) & 15u;
                    p[j] = DOTA(as_char4((nb * 0x00204081u) & 0x01010101u), xv, p[j]);
                }
            }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) acc[j] += s[j] * ss.x * ((float)(2 * p[j]) - ss.y);
    }
    FINISH
}
#elif METHOD == 5
// int8 activations as 8 bit planes: pos = sum_b 2^b popcount(w & plane_b), plane 7 negative.
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const uint4* restrict planes, __global float* restrict out, ARGS,
          __global const float2* restrict xs) {
    SETUP
    for (int u = 0; u < U; ++u) {
        LOADW
        int4 p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) p[j] = (int4)(0);
        const float2 ss = xs[u];
        #pragma unroll
        for (int k = 7; k >= 0; --k) {
            const uint4 pl = planes[u * 8 + k];
            #pragma unroll
            for (int j = 0; j < RPL; ++j) {
                const int4 c = as_int4(popcount(b[j] & pl));
                p[j] = (k == 7) ? -c : (p[j] << 1) + c;
            }
        }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j)
            acc[j] += s[j] * ss.x * ((float)(2 * (p[j].x + p[j].y + p[j].z + p[j].w)) - ss.y);
    }
    FINISH
}
#elif METHOD == 6
// Table lookup with the weights read through a 2D image (RGBA32UI, width NT, height U).
__constant sampler_t S0 = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__read_only image2d_t bits_i, __global const half* restrict scales_t,
          __global const half* restrict lut, __global float* restrict out, ARGS) {
    SETUP
    for (int u = 0; u < U; ++u) {
        __global const half* L = lut + (size_t)u * 512;
        #pragma unroll
        for (int j = 0; j < RPL; ++j) {
            const uint4 b = read_imageui(bits_i, S0, (int2)(rows[j], u));
            const float s = vload_half((size_t)u * NT + rows[j], scales_t);
            float p = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                #pragma unroll
                for (int g = 0; g < 8; ++g)
                    p += vload_half(((((const uint*)&b)[q] >> (4 * g)) & 15u) + (uint)(q * 8 + g) * 16u, L);
            acc[j] += s * p;
        }
    }
    FINISH
}
#elif METHOD == 7
// Byte table: 256 sums per 8 activations, half as many lookups but 8 cache lines per table.
inline float16 nsum(const float4 v) {
    const float4 lo = (float4)(-v.x - v.y, v.x - v.y, v.y - v.x, v.x + v.y);
    const float4 hi = (float4)(-v.z - v.w, v.z - v.w, v.w - v.z, v.z + v.w);
    return (float16)(lo + hi.x, lo + hi.y, lo + hi.z, lo + hi.w);
}
__kernel void lut8(__global const float* restrict x, __global half* restrict lut, const int K, const int M) {
    const int i = (int)get_global_id(0), h = (int)get_global_id(1);
    const float16 lo = nsum(vload4(i * 2, x));
    float hi[16]; vstore16(nsum(vload4(i * 2 + 1, x)), 0, hi);
    vstore_half16(lo + hi[h], i * 16 + h, lut);
}
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const half* restrict lut, __global float* restrict out, ARGS) {
    SETUP
    for (int u = 0; u < U; ++u) {
        __global const half* L = lut + (size_t)u * 4096;
        #pragma unroll
        for (int j = 0; j < RPL; ++j) {
            const size_t wi = (size_t)u * NT + rows[j];
            const uint4 b = bits_t[wi]; const float s = vload_half(wi, scales_t);
            float p = 0.0f;
#define B8(w, q) p += vload_half((w) & 255u, L + (q) * 1024) + vload_half(((w) >> 8) & 255u, L + (q) * 1024 + 256) \
                    + vload_half(((w) >> 16) & 255u, L + (q) * 1024 + 512) + vload_half((w) >> 24, L + (q) * 1024 + 768);
            B8(b.x, 0) B8(b.y, 1) B8(b.z, 2) B8(b.w, 3)
            acc[j] += s * p;
        }
    }
    FINISH
}
#elif METHOD == 8
// Nibble table, one weight word at a time in a real loop (keeps few addresses live).
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint* restrict bw, __global const half* restrict scales_t,
          __global const lut_t* restrict lut, __global float* restrict out, ARGS) {
    SETUP
    for (int u = 0; u < U; ++u) {
        float p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) p[j] = 0.0f;
        for (int q = 0; q < 4; ++q) {
            __global const lut_t* L = lut + (size_t)(u * 4 + q) * 128;
            #pragma unroll
            for (int j = 0; j < RPL; ++j) {
                const uint w = bw[((size_t)u * NT + rows[j]) * 4 + q];
#define N8(k) LL(L + (k) * 16, (w >> (4 * (k))) & 15u)
                p[j] += (N8(0) + N8(1)) + (N8(2) + N8(3)) + (N8(4) + N8(5)) + (N8(6) + N8(7));
            }
        }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) acc[j] += vload_half((size_t)u * NT + rows[j], scales_t) * p[j];
    }
    FINISH
}
#elif METHOD == 9 || METHOD == 10 || METHOD == 11
// Bit planes again, other instruction mixes. PL planes (8..16), top plane negative.
//  9: horizontal count first, then one shift-add per plane.   10: plane loop kept rolled.
//  11: popcounts weighted with mad24 instead of shifting.
#if METHOD == 10
#define PUNROLL __attribute__((opencl_unroll_hint(1)))
#else
#define PUNROLL __attribute__((opencl_unroll_hint(16)))
#endif
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const uint4* restrict planes, __global float* restrict out, ARGS,
          __global const float2* restrict xs) {
    SETUP
    for (int u = 0; u < U; ++u) {
        LOADW
        int p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) p[j] = 0;
        const float2 ss = xs[u];
        PUNROLL
        for (int k = 0; k < PL; ++k) {
            const uint4 pl = planes[u * PL + PL - 1 - k];
            #pragma unroll
            for (int j = 0; j < RPL; ++j) {
                const uint4 c = popcount(b[j] & pl);
                const int h = (int)((c.x + c.y) + (c.z + c.w));
#if METHOD == 11
                p[j] = mad24(h, k == 0 ? -(1 << (PL - 1)) : (1 << (PL - 1 - k)), p[j]);
#else
                p[j] = (k == 0) ? -h : (p[j] << 1) + h;
#endif
            }
        }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) acc[j] += s[j] * ss.x * ((float)(2 * p[j]) - ss.y);
    }
    FINISH
}
#elif METHOD == 12
// Integer dot product without unpacking: (w >> i) & 0x01010101 is four weights (bits i, i+8,
// i+16, i+24) as 0/1 bytes in one instruction, so x is stored permuted to match.
// PL 8: int8 activations. PL 16: int16 activations as a signed high and an unsigned low byte.
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_accumulate_int8 : enable
#ifdef NOACC
#define DOTA(a, b, c) ((c) + arm_dot((a), (b)))
#else
#define DOTA(a, b, c) arm_dot_acc((a), (b), (c))
#endif
// xq per unit: 32 uints (word q, bit i) of high bytes, then 32 uints of low bytes when PL 16.
__kernel void quant(__global const float* restrict x, __global uint* restrict xq, __global float2* restrict xs, const int K, const int M) {
    const int u = (int)get_global_id(0);
    __global const float* p = x + u * 128;
    float4 m = (float4)(0.0f);
    #pragma unroll 4
    for (int i = 0; i < 32; ++i) m = fmax(m, fabs(vload4(i, p)));
    const float mx = fmax(fmax(m.x, m.y), fmax(m.z, m.w));
    const float top = (float)((1 << (PL - 1)) - 1);
    const float inv = mx > 0.0f ? top / mx : 0.0f;
    int sum = 0;
    for (int q = 0; q < 4; ++q) {
        const int8 a = convert_int8_rte(vload8(q * 4 + 0, p) * inv), b = convert_int8_rte(vload8(q * 4 + 1, p) * inv),
                   c = convert_int8_rte(vload8(q * 4 + 2, p) * inv), d = convert_int8_rte(vload8(q * 4 + 3, p) * inv);
        const int8 t = a + b + c + d; const int4 t4 = t.lo + t.hi; sum += t4.x + t4.y + t4.z + t4.w;
#define PACK(sh) ((as_uint8(a >> (sh)) & 255u) | ((as_uint8(b >> (sh)) & 255u) << 8) | ((as_uint8(c >> (sh)) & 255u) << 16) | (as_uint8(d >> (sh)) << 24))
        vstore8(PACK(PL - 8), q, xq + u * (PL * 4));
#if PL == 16
        vstore8(PACK(0), q + 4, xq + u * (PL * 4));
#endif
    }
    xs[u] = (float2)(mx / top, (float)sum);
}
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const uint4* restrict xq, __global float* restrict out, ARGS,
          __global const float2* restrict xs) {
    SETUP
    for (int u = 0; u < U; ++u) {
        LOADW
        int hi[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) hi[j] = 0;
#if PL == 16
        uint lo[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) lo[j] = 0;
#endif
        const float2 ss = xs[u];
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 xh = xq[u * PL + q * 2 + h];
#if PL == 16
                const uint4 xl = xq[u * 16 + 8 + q * 2 + h];
#endif
                #pragma unroll
                for (int j = 0; j < RPL; ++j) {
                    const uint w = ((const uint*)&b[j])[q];
#define D(i, c) { const uint m = (w >> (h * 4 + (i))) & 0x01010101u; hi[j] = DOTA(as_char4(m), as_char4(xh.c), hi[j]); DL(m, c) }
#if PL == 16
#define DL(m, c) lo[j] = DOTA(as_uchar4(m), as_uchar4(xl.c), lo[j]);
#else
#define DL(m, c)
#endif
                    D(0, x) D(1, y) D(2, z) D(3, w)
                }
            }
        #pragma unroll
        for (int j = 0; j < RPL; ++j) {
#if PL == 16
            const int pos = (hi[j] << 8) + (int)lo[j];
#else
            const int pos = hi[j];
#endif
            acc[j] += s[j] * ss.x * ((float)(2 * pos) - ss.y);
        }
    }
    FINISH
}
#elif METHOD >= 13 && METHOD <= 15
// Batched form of METHOD 12 (16-bit): the weight loads and the mask extraction are shared by MB tokens.
// xq [U][MB][16] uint4, xs [U][MB] float2, out [MB][N].
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_accumulate_int8 : enable
#define DOTA(a, b, c) arm_dot_acc((a), (b), (c))
__kernel void quant(__global const float* restrict x, __global uint* restrict xq, __global float2* restrict xs, const int K, const int M) {
    const int u = (int)get_global_id(0), tk = (int)get_global_id(1);
    __global const float* p = x + (size_t)tk * K + u * 128;
    __global uint* o = xq + (u * MB + tk) * (PL * 4);
    float4 m = (float4)(0.0f);
    #pragma unroll 4
    for (int i = 0; i < 32; ++i) m = fmax(m, fabs(vload4(i, p)));
    const float mx = fmax(fmax(m.x, m.y), fmax(m.z, m.w));
    const float top = (float)((1 << (PL - 1)) - 1);
    const float inv = mx > 0.0f ? top / mx : 0.0f;
    int sum = 0;
    for (int q = 0; q < 4; ++q) {
        const int8 a = convert_int8_rte(vload8(q * 4 + 0, p) * inv), b = convert_int8_rte(vload8(q * 4 + 1, p) * inv),
                   c = convert_int8_rte(vload8(q * 4 + 2, p) * inv), d = convert_int8_rte(vload8(q * 4 + 3, p) * inv);
        const int8 t = a + b + c + d; const int4 t4 = t.lo + t.hi; sum += t4.x + t4.y + t4.z + t4.w;
#define PACK(sh) ((as_uint8(a >> (sh)) & 255u) | ((as_uint8(b >> (sh)) & 255u) << 8) | ((as_uint8(c >> (sh)) & 255u) << 16) | (as_uint8(d >> (sh)) << 24))
        vstore8(PACK(PL - 8), q, o);
#if PL == 16
        vstore8(PACK(0), q + 4, o);
#endif
    }
    xs[u * MB + tk] = (float2)(mx / top, (float)sum);
}
// Same result as quant, 32 lanes per unit: lane (q, bit) owns the 4 activations that share one uint.
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void quant_par(__global const float* restrict x, __global uint* restrict xq, __global float2* restrict xs, const int K, const int M) {
    const int u = (int)get_group_id(0), tk = (int)get_group_id(1), l = (int)get_local_id(0);
    __global const float* p = x + (size_t)tk * K + u * 128 + (l >> 3) * 32 + (l & 7);
    const float4 v = (float4)(p[0], p[8], p[16], p[24]);
    const float4 av = fabs(v);
    __local float lm[32]; __local int ls[32];
    lm[l] = fmax(fmax(av.x, av.y), fmax(av.z, av.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    const float8 m8 = fmax(fmax(vload8(0, lm), vload8(1, lm)), fmax(vload8(2, lm), vload8(3, lm)));
    const float4 m4 = fmax(m8.lo, m8.hi);
    const float mx = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
    const float top = (float)((1 << (PL - 1)) - 1);
    const int4 a = convert_int4_rte(v * (mx > 0.0f ? top / mx : 0.0f));
    __global uint* o = xq + (u * MB + tk) * (PL * 4) + l;
    const uint4 h = as_uint4(a >> (PL - 8)) & 255u;
    o[0] = h.x | (h.y << 8) | (h.z << 16) | (h.w << 24);
#if PL == 16
    const uint4 w = as_uint4(a) & 255u;
    o[32] = w.x | (w.y << 8) | (w.z << 16) | (w.w << 24);
#endif
    ls[l] = a.x + a.y + a.z + a.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) {
        const int8 s8 = vload8(0, ls) + vload8(1, ls) + vload8(2, ls) + vload8(3, ls);
        const int4 s4 = s8.lo + s8.hi;
        xs[u * MB + tk] = (float2)(mx / top, (float)(s4.x + s4.y + s4.z + s4.w));
    }
}
#if METHOD >= 14
// 14: one weight word per loop turn (the loop keeps the scheduler from hoisting all x loads).
// 15: two weight words per turn.
#define DOTS(j, m, mk, xh, xl) \
    hi[j][m] = DOTA(as_char4((mk).x), as_char4((xh).x), hi[j][m]); hi[j][m] = DOTA(as_char4((mk).y), as_char4((xh).y), hi[j][m]); \
    hi[j][m] = DOTA(as_char4((mk).z), as_char4((xh).z), hi[j][m]); hi[j][m] = DOTA(as_char4((mk).w), as_char4((xh).w), hi[j][m]); \
    DOTL(j, m, mk, xl)
#if PL == 16
#define DOTL(j, m, mk, xl) \
    lo[j][m] = DOTA(as_uchar4((mk).x), as_uchar4((xl).x), lo[j][m]); lo[j][m] = DOTA(as_uchar4((mk).y), as_uchar4((xl).y), lo[j][m]); \
    lo[j][m] = DOTA(as_uchar4((mk).z), as_uchar4((xl).z), lo[j][m]); lo[j][m] = DOTA(as_uchar4((mk).w), as_uchar4((xl).w), lo[j][m]);
#else
#define DOTL(j, m, mk, xl)
#endif
#define WPT (METHOD - 13)
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const uint4* restrict xq, __global float* restrict out, ARGS,
          __global const float2* restrict xs) {
    const int t = (int)get_local_id(0);
    const int r0 = (int)get_group_id(0) * (WG * RPL) + t;
    const int U = K >> 7;
    float acc[RPL][MB]; int rows[RPL];
    #pragma unroll
    for (int j = 0; j < RPL; ++j) { rows[j] = min(r0 + j * WG, N - 1) + row_off;
        _Pragma("unroll") for (int m = 0; m < MB; ++m) acc[j][m] = 0.0f; }
    for (int u = 0; u < U; ++u) {
        uint4 b[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) b[j] = bits_t[(size_t)u * NT + rows[j]];
        int hi[RPL][MB]; uint lo[RPL][MB];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) _Pragma("unroll") for (int m = 0; m < MB; ++m) { hi[j][m] = 0; lo[j][m] = 0; }
        __global const uint4* X = xq + u * (PL * MB);
        for (int q = 0; q < 4; q += WPT) {
            #pragma unroll
            for (int v = 0; v < WPT; ++v)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
#if MB > 1
                uint4 mk[RPL];
                _Pragma("unroll") for (int j = 0; j < RPL; ++j)
                    mk[j] = ((uint4)(v ? b[j].y : b[j].x) >> (uint4)(h * 4, h * 4 + 1, h * 4 + 2, h * 4 + 3)) & 0x01010101u;
#endif
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const uint4 xh = X[m * PL + (q + v) * 2 + h];
#if PL == 16
                    const uint4 xl = X[m * PL + 8 + (q + v) * 2 + h];
#endif
                    #pragma unroll
                    for (int j = 0; j < RPL; ++j) {
#if MB > 1
                        DOTS(j, m, mk[j], xh, xl)
#else
                        const uint4 mk = ((uint4)(v ? b[j].y : b[j].x) >> (uint4)(h * 4, h * 4 + 1, h * 4 + 2, h * 4 + 3)) & 0x01010101u;
                        DOTS(j, m, mk, xh, xl)
#endif
                    }
                }
            }
            _Pragma("unroll") for (int j = 0; j < RPL; ++j) b[j] = WPT == 1 ? b[j].yzww : b[j].zwzw;
        }
        float s[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) s[j] = vload_half((size_t)u * NT + rows[j], scales_t);
        #pragma unroll
        for (int m = 0; m < MB; ++m) {
            const float2 ss = xs[u * MB + m];
            #pragma unroll
            for (int j = 0; j < RPL; ++j) {
#if PL == 16
                const int pos = (hi[j][m] << 8) + (int)lo[j][m];
#else
                const int pos = hi[j][m];
#endif
                acc[j][m] += s[j] * ss.x * ((float)(2 * pos) - ss.y);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < RPL; ++j) { const int n = r0 + j * WG;
        if (n < N) { _Pragma("unroll") for (int m = 0; m < MB; ++m) if (m < M) out[(size_t)m * N + n] = acc[j][m]; } }
}
#else
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const uint4* restrict xq, __global float* restrict out, ARGS,
          __global const float2* restrict xs) {
    const int t = (int)get_local_id(0);
    const int r0 = (int)get_group_id(0) * (WG * RPL) + t;
    const int U = K >> 7;
    float acc[RPL][MB]; int rows[RPL];
    #pragma unroll
    for (int j = 0; j < RPL; ++j) { rows[j] = min(r0 + j * WG, N - 1) + row_off;
        _Pragma("unroll") for (int m = 0; m < MB; ++m) acc[j][m] = 0.0f; }
    for (int u = 0; u < U; ++u) {
        LOADW
        int hi[RPL][MB]; uint lo[RPL][MB];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) _Pragma("unroll") for (int m = 0; m < MB; ++m) { hi[j][m] = 0; lo[j][m] = 0; }
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 mk[RPL];
                _Pragma("unroll") for (int j = 0; j < RPL; ++j)
                    mk[j] = ((uint4)(((const uint*)&b[j])[q]) >> (uint4)(h * 4, h * 4 + 1, h * 4 + 2, h * 4 + 3)) & 0x01010101u;
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const uint4 xh = xq[(u * MB + m) * PL + q * 2 + h];
#if PL == 16
                    const uint4 xl = xq[(u * MB + m) * PL + 8 + q * 2 + h];
#endif
                    #pragma unroll
                    for (int j = 0; j < RPL; ++j) {
                        hi[j][m] = DOTA(as_char4(mk[j].x), as_char4(xh.x), hi[j][m]); hi[j][m] = DOTA(as_char4(mk[j].y), as_char4(xh.y), hi[j][m]);
                        hi[j][m] = DOTA(as_char4(mk[j].z), as_char4(xh.z), hi[j][m]); hi[j][m] = DOTA(as_char4(mk[j].w), as_char4(xh.w), hi[j][m]);
#if PL == 16
                        lo[j][m] = DOTA(as_uchar4(mk[j].x), as_uchar4(xl.x), lo[j][m]); lo[j][m] = DOTA(as_uchar4(mk[j].y), as_uchar4(xl.y), lo[j][m]);
                        lo[j][m] = DOTA(as_uchar4(mk[j].z), as_uchar4(xl.z), lo[j][m]); lo[j][m] = DOTA(as_uchar4(mk[j].w), as_uchar4(xl.w), lo[j][m]);
#endif
                    }
                }
            }
        #pragma unroll
        for (int m = 0; m < MB; ++m) {
            const float2 ss = xs[u * MB + m];
            #pragma unroll
            for (int j = 0; j < RPL; ++j) {
#if PL == 16
                const int pos = (hi[j][m] << 8) + (int)lo[j][m];
#else
                const int pos = hi[j][m];
#endif
                acc[j][m] += s[j] * ss.x * ((float)(2 * pos) - ss.y);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < RPL; ++j) { const int n = r0 + j * WG;
        if (n < N) { _Pragma("unroll") for (int m = 0; m < MB; ++m) if (m < M) out[(size_t)m * N + n] = acc[j][m]; } }
}
#endif
#elif METHOD == 16
// Nibble table for MB tokens, per-unit partial sums in fp16 (MB 2/4/8/16), then fp32.
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
typedef CAT(half, MB) hv; typedef CAT(float, MB) fv;
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cand(__global const uint4* restrict bits_t, __global const half* restrict scales_t,
          __global const half* restrict lut, __global float* restrict out, ARGS) {
    const int t = (int)get_local_id(0);
    const int r0 = (int)get_group_id(0) * (WG * RPL) + t;
    const int U = K >> 7;
    fv acc[RPL]; int rows[RPL];
    _Pragma("unroll") for (int j = 0; j < RPL; ++j) { acc[j] = (fv)(0.0f); rows[j] = min(r0 + j * WG, N - 1) + row_off; }
    for (int u = 0; u < U; ++u) {
        LOADW
        hv p[RPL];
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) p[j] = (hv)(0.0h);
        for (int q = 0; q < 4; ++q) {
            __global const half* L = lut + (size_t)(u * 4 + q) * (128 * MB);
            #pragma unroll
            for (int j = 0; j < RPL; ++j) {
                const uint w = b[j].x;
#define HN(k) CAT(vload, MB)(((w >> (4 * (k))) & 15u) + (k) * 16u, L)
                p[j] += ((HN(0) + HN(1)) + (HN(2) + HN(3))) + ((HN(4) + HN(5)) + (HN(6) + HN(7)));
                b[j] = b[j].yzww;
            }
        }
        _Pragma("unroll") for (int j = 0; j < RPL; ++j) acc[j] += s[j] * CAT(convert_float, MB)(p[j]);
    }
    #pragma unroll
    for (int j = 0; j < RPL; ++j) { const int n = r0 + j * WG;
        if (n < N) { const float* a = (const float*)&acc[j]; _Pragma("unroll") for (int m = 0; m < MB; ++m) if (m < M) out[(size_t)m * N + n] = a[m]; } }
}
#endif
