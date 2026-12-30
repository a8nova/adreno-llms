// Matrix product, the bulk of the work: Y[m, n] = act(sum_k X[m, k] W[n, k] + b[n]) (+ res[m, n]).
// Weights are fp16, read with vload_half4 (core OpenCL, no cl_khr_fp16 needed); activations and sums are fp32.
// W is packed [K/4][N][4] by scripts/convert_weights.py. One work-item makes R rows x 4 columns, with no local memory
// and no barrier, so any work-group size is valid. R is chosen per GPU at the first start (src/tune.h).
// N % 4 == 0 and K % 4 == 0. has_res: 1 adds res, 2 adds what Y already holds. The same buffer must never be bound as
// both res and Y: Samsung's Xclipse driver then starts the next kernel before this one has written Y.
#ifndef R
#define R 4
#endif

#define ACT_NONE 0
#define ACT_SWOOSHL 1
#define ACT_SWOOSHR 2
#define ACT_TANH_SUM 3  // tanh(product + res), the joiner

// scaling.py SwooshL: logaddexp(0, x - 4) - 0.08 x - 0.035; SwooshR: logaddexp(0, x - 1) - 0.08 x - 0.313261687
inline float4 softplus4(float4 z) { return fmax(z, (float4)(0.0f)) + log(1.0f + exp(-fabs(z))); }

#if R == 1
#define ROWS(F) F(0)
#elif R == 2
#define ROWS(F) F(0) F(1)
#elif R == 4
#define ROWS(F) F(0) F(1) F(2) F(3)
#elif R == 8
#define ROWS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
#endif

__kernel void linear(__global const float* restrict X, int ldx, __global const half* restrict W,
                     __global const float* restrict bias, int has_bias, __global float* Y, int ldy,
                     __global const float* res, int res_off, int ldr, int has_res, int M, int N, int K, int act) {
  const int n0 = get_global_id(0) * 4, m0 = get_global_id(1) * R;
  if (n0 >= N || m0 >= M) return;
  __global const half* w = W + n0 * 4;
  const int wstep = N * 4;
#define DECL(i) __global const float* x##i = X + min(m0 + i, M - 1) * ldx; float4 a##i = (float4)(0.0f);
  ROWS(DECL)
  for (int k = 0; k < K; k += 4, w += wstep) {
    const float4 w0 = vload_half4(0, w), w1 = vload_half4(1, w), w2 = vload_half4(2, w), w3 = vload_half4(3, w);
    const float4 c0 = (float4)(w0.x, w1.x, w2.x, w3.x), c1 = (float4)(w0.y, w1.y, w2.y, w3.y);
    const float4 c2 = (float4)(w0.z, w1.z, w2.z, w3.z), c3 = (float4)(w0.w, w1.w, w2.w, w3.w);
#define STEP(i) { const float4 x = vload4(0, x##i + k); a##i += x.x * c0; a##i += x.y * c1; a##i += x.z * c2; a##i += x.w * c3; }
    ROWS(STEP)
  }
  const float4 b = has_bias ? vload4(0, bias + n0) : (float4)(0.0f);
#define OUT(i)                                                                                          \
  if (m0 + i < M) {                                                                                     \
    float4 v = a##i + b;                                                                                \
    if (act == ACT_SWOOSHL) v = softplus4(v - 4.0f) - 0.08f * v - 0.035f;                               \
    else if (act == ACT_SWOOSHR) v = softplus4(v - 1.0f) - 0.08f * v - 0.313261687f;                    \
    if (has_res == 2) v += vload4(0, Y + (m0 + i) * ldy + n0);                                          \
    else if (has_res) v += vload4(0, res + res_off + (m0 + i) * ldr + n0);                                   \
    if (act == ACT_TANH_SUM) v = tanh(v);                                                               \
    vstore4(v, 0, Y + (m0 + i) * ldy + n0);                                                             \
  }
  ROWS(OUT)
}
