// Matrix product, the bulk of the work: Y[m, n] = act(sum_k X[m, k] W[n, k] + b[n]) (+ res[m, n]).
// BITS is the size of a weight: 4 and 8 (whole numbers, times one fp16 scale per row and 64 columns) or 16 (fp16). They
// stay that small in memory and are unpacked here; activations and sums are fp32. Packed by scripts/convert_*.py:
//   4   uint [K/8][N], the 8 columns from the lowest 4 bits up, two's complement      S [ceil(K/64)][N]
//   8   char [K/4][N/4][4 columns][4 rows]                                            S [ceil(K/64)][N]
//   16  half [K/4][N][4 columns]
// One work-item makes R rows x 4 columns, with no local memory and no barrier, so any work-group size is valid. R is
// chosen per GPU at the first start (src/linear.h). N % 4 == 0, K % 4 == 0 (4 bits: K % 8 == 0). Only core OpenCL.
// HALF, a choice for 4 bits on GPUs with cl_khr_fp16, adds up each group of 64 columns in fp16 and the groups in fp32:
// 10 to 20% faster on Mali-G52 and G57, slower on Adreno 830, Xclipse 940, Mali-G715 and PowerVR DXT.
// has_res: 1 adds res, 2 adds what Y already holds. The same buffer must never be bound as both res and Y:
// Samsung's Xclipse driver then starts the next kernel before this one has written Y.
#ifndef BITS
#define BITS 16
#endif
#ifndef R
#define R 4
#endif

#define ACT_NONE 0
#define ACT_SWOOSHL 1
#define ACT_SWOOSHR 2
#define ACT_TANH_SUM 3  // tanh(product + res), the joiner
#define ACT_SILU 4
#define ACT_SWASH 5     // zapformer_modules.py swash: 0.25 logaddexp(0, 4x - 1) - 0.08 x - 0.07831542175

// scaling.py SwooshL: logaddexp(0, x - 4) - 0.08 x - 0.035; SwooshR: logaddexp(0, x - 1) - 0.08 x - 0.313261687
inline float4 softplus4(float4 z) { return fmax(z, (float4)(0.0f)) + log(1.0f + exp(-fabs(z))); }

#ifdef HALF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef half4 sum4;
#define SHRINK 0.125f   // on the way into fp16, so that 64 products of up to 8 x |x| stay in its range
#else
typedef float4 sum4;
#endif

#if R == 1
#define ROWS(F) F(0)
#elif R == 2
#define ROWS(F) F(0) F(1)
#elif R == 4
#define ROWS(F) F(0) F(1) F(2) F(3)
#elif R == 8
#define ROWS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
#endif

#if BITS == 4
typedef uint weight_t;
#define COLS 8
#define WSTEP N
#define WAT n0
#ifdef HALF
#define NIB(u, up) convert_half4(as_short4(u << (ushort4)(up)) >> (short4)(12))
#define LOADX(i) const half8 x = convert_half8(vload8(0, x##i + k) * SHRINK);
#define UNPACK                                                                                              \
  const ushort8 v = as_ushort8(vload4(0, w));                                                               \
  const ushort4 lo = v.s0246, hi = v.s1357;                                                                 \
  const half4 c0 = NIB(lo, 12), c1 = NIB(lo, 8), c2 = NIB(lo, 4), c3 = NIB(lo, 0);                          \
  const half4 c4 = NIB(hi, 12), c5 = NIB(hi, 8), c6 = NIB(hi, 4), c7 = NIB(hi, 0);
#else
#define LOADX(i) const float8 x = vload8(0, x##i + k);
#define UNPACK                                                                                              \
  const uint4 v = vload4(0, w);                                                                             \
  const float4 c0 = convert_float4(as_int4(v << 28) >> 28), c1 = convert_float4(as_int4(v << 24) >> 28);    \
  const float4 c2 = convert_float4(as_int4(v << 20) >> 28), c3 = convert_float4(as_int4(v << 16) >> 28);    \
  const float4 c4 = convert_float4(as_int4(v << 12) >> 28), c5 = convert_float4(as_int4(v << 8) >> 28);     \
  const float4 c6 = convert_float4(as_int4(v << 4) >> 28), c7 = convert_float4(as_int4(v) >> 28);
#endif
#define STEP(i) {                                                                                           \
    LOADX(i)                                                                                                \
    g##i += x.s0 * c0; g##i += x.s1 * c1; g##i += x.s2 * c2; g##i += x.s3 * c3;                             \
    g##i += x.s4 * c4; g##i += x.s5 * c5; g##i += x.s6 * c6; g##i += x.s7 * c7; }
#elif BITS == 8
typedef char weight_t;
#define COLS 4
#define WSTEP (N * 4)
#define WAT (n0 * 4)
#define UNPACK                                                                                              \
  const char16 v = vload16(0, w);                                                                           \
  const float4 c0 = convert_float4(v.s0123), c1 = convert_float4(v.s4567);                                  \
  const float4 c2 = convert_float4(v.s89ab), c3 = convert_float4(v.scdef);
#else
typedef half weight_t;
#define COLS 4
#define WSTEP (N * 4)
#define WAT (n0 * 4)
#define UNPACK                                                                                              \
  const float4 w0 = vload_half4(0, w), w1 = vload_half4(1, w), w2 = vload_half4(2, w), w3 = vload_half4(3, w); \
  const float4 c0 = (float4)(w0.x, w1.x, w2.x, w3.x), c1 = (float4)(w0.y, w1.y, w2.y, w3.y);                \
  const float4 c2 = (float4)(w0.z, w1.z, w2.z, w3.z), c3 = (float4)(w0.w, w1.w, w2.w, w3.w);
#endif
#ifndef STEP
#define STEP(i) { const float4 x = vload4(0, x##i + k); g##i += x.x * c0; g##i += x.y * c1; g##i += x.z * c2; g##i += x.w * c3; }
#endif

__kernel void linear(__global const float* restrict X, int ldx, __global const weight_t* restrict W, __global const half* restrict S,
                     __global const float* restrict bias, int has_bias, __global float* Y, int y_off, int ldy,
                     __global const float* res, int res_off, int ldr, int has_res, int M, int N, int K, int act) {
  const int n0 = get_global_id(0) * 4, m0 = get_global_id(1) * R;
  if (n0 >= N || m0 >= M) return;
  __global const weight_t* w = W + WAT;
#define DECL(i) __global const float* x##i = X + min(m0 + i, M - 1) * ldx; float4 a##i = (float4)(0.0f);
#define DECG(i) sum4 g##i = (sum4)(0.0f);
  ROWS(DECL)
#if BITS == 16
#define ADDG(i) a##i = g##i;
  ROWS(DECG)
  for (int k = 0; k < K; k += COLS, w += WSTEP) {
    UNPACK
    ROWS(STEP)
  }
  ROWS(ADDG)
#else
#ifdef HALF
#define ADDG(i) a##i += convert_float4(g##i) * (s / SHRINK);
#else
#define ADDG(i) a##i += g##i * s;
#endif
  for (int from = 0, part = 0; from < K; from += 64, part++) {
    const int to = min(from + 64, K);
    ROWS(DECG)
    for (int k = from; k < to; k += COLS, w += WSTEP) {
      UNPACK
      ROWS(STEP)
    }
    const float4 s = vload_half4(0, S + part * N + n0);
    ROWS(ADDG)
  }
#endif
  const float4 b = has_bias ? vload4(0, bias + n0) : (float4)(0.0f);
#define OUT(i)                                                                                          \
  if (m0 + i < M) {                                                                                     \
    float4 v = a##i + b;                                                                                \
    if (act == ACT_SWOOSHL) v = softplus4(v - 4.0f) - 0.08f * v - 0.035f;                               \
    else if (act == ACT_SWOOSHR) v = softplus4(v - 1.0f) - 0.08f * v - 0.313261687f;                    \
    else if (act == ACT_SILU) v = v / (1.0f + exp(-v));                                                 \
    else if (act == ACT_SWASH) v = 0.25f * softplus4(4.0f * v - 1.0f) - 0.08f * v - 0.07831542175f;     \
    if (has_res == 2) v += vload4(0, Y + y_off + (m0 + i) * ldy + n0);                                          \
    else if (has_res) v += vload4(0, res + res_off + (m0 + i) * ldr + n0);                                   \
    if (act == ACT_TANH_SUM) v = tanh(v);                                                               \
    vstore4(v, 0, Y + y_off + (m0 + i) * ldy + n0);                                                             \
  }
  ROWS(OUT)
}
