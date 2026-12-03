// Vision tower GEMM: Y[M,N] = act(X[M,K] . WT[K,N] + b[N])   (nn.Linear with the weight pre-transposed)
//
// Replaces CLBlast for the tower: CLBlast compiled itself in every process (no on-disk cache), and its
// fp16 path accumulated in half (min cosine 0.95 over 27 blocks). Here the weights are half, the
// activations storage_t, every accumulator float, and the bias add (plus the MLP's GELU) is fused.
//
// WT is K-major ([K][N], half), written by vision_dequant.cl, so at a fixed k a row of work-items reads one
// contiguous run of N. Two kernels; which one, and its tile, is picked per device by --vision-gemm-bench
// (VisionModel::bench_gemm) because the right shape is not guessable:
//   gemm_direct  no local memory: each work-item computes TM rows x TN columns straight from global/L1.
//   gemm_xwt     X and WT staged through local memory, KC values of k at a time (TM = 4, TN = 8).
// mad(), never fma(): OpenCL's fma() must be correctly rounded, and on the Adreno 840 it is emulated in
// software. Every variant here ran at the same 14 GFLOP/s with fma() (CLBlast does ~365 on this phone).
// Requires N % TN == 0 and K % 4 == 0 (checked on the host). M need not be a tile multiple.

#ifdef USE_FP16
  #pragma OPENCL EXTENSION cl_khr_fp16 : enable
  typedef half storage_t;
  #define LOADX4(p, i)   vload_half4(0, (p) + (i))
#else
  typedef float storage_t;
  #define LOADX4(p, i)   vload4(0, (p) + (i))
#endif
#ifdef YF
  typedef float y_t;
#else
  typedef storage_t y_t;
#endif

#ifndef WX
#define WX 8
#endif
#ifndef WY
#define WY 8
#endif
#ifndef TM
#define TM 4
#endif
#ifndef TN
#define TN 8
#endif
#ifndef KC
#define KC 16
#endif

// -DYF: Y is float whatever storage_t is (attention scores feed a softmax).
#if TN == 8
  typedef float8 accv;
  #define CONVACC         convert_float8
  #define LOADW(p)        vload_half8(0, (p))
  #ifdef USE_FP16
    #define LOADB(p, i)     vload_half8(0, (p) + (i))
  #else
    #define LOADB(p, i)     vload8(0, (p) + (i))
  #endif
  #if defined(USE_FP16) && !defined(YF)
    #define STOREY(p, i, v) vstore_half8_rte((v), 0, (p) + (i))
  #else
    #define STOREY(p, i, v) vstore8((v), 0, (p) + (i))
  #endif
#elif TN == 4
  typedef float4 accv;
  #define CONVACC         convert_float4
  #define LOADW(p)        vload_half4(0, (p))
  #ifdef USE_FP16
    #define LOADB(p, i)     vload_half4(0, (p) + (i))
  #else
    #define LOADB(p, i)     vload4(0, (p) + (i))
  #endif
  #if defined(USE_FP16) && !defined(YF)
    #define STOREY(p, i, v) vstore_half4_rte((v), 0, (p) + (i))
  #else
    #define STOREY(p, i, v) vstore4((v), 0, (p) + (i))
  #endif
#else
  #error TN must be 4 or 8
#endif

inline accv epilogue(accv y, const int act) {
    if (act == 1) {                 // GELU, tanh form (block MLP)
        const accv inner = 0.7978845608028654f * (y + 0.044715f * y * y * y);
        return 0.5f * y * (1.0f + tanh(inner));
    }
    if (act == 2) return 0.5f * y * (1.0f + erf(y * 0.70710678118654752440f));   // erf form (merger)
    return y;
}

// One accumulator per row, written out by name so nothing is indexed at run time (a runtime-indexed private
// array is placed in private memory, which on Adreno is global memory).
#define ROWS(F) F(0) F(1) TM_MORE(F)
#if TM == 2
  #define TM_MORE(F)
#elif TM == 4
  #define TM_MORE(F) F(2) F(3)
#elif TM == 8
  #define TM_MORE(F) F(2) F(3) F(4) F(5) F(6) F(7)
#else
  #error TM must be 2, 4 or 8
#endif

__kernel __attribute__((reqd_work_group_size(WX, WY, 1)))
void gemm_direct(__global const storage_t* X, __global const half* WT, __global const storage_t* b,
                 __global y_t* Y, const int M, const int N, const int K, const int act,
                 // batch (group id 2) and layout: element offsets, per-batch strides, Y row stride.
                 // act bit 2 = no bias. A plain nn.Linear is ldy = N, offsets 0, one batch.
                 const int ldy, const int xo, const int wo, const int yo, const int sx, const int sw, const int sy)
{
    const int z = get_group_id(2);
    X += xo + (size_t)z * sx; WT += wo + (size_t)z * sw; Y += yo + (size_t)z * sy;
    const int n = (get_group_id(0) * WX + get_local_id(0)) * TN;
    const int m0 = (get_group_id(1) * WY + get_local_id(1)) * TM;
    const int nn = min(n, N - TN);
    #define DECL(i) accv acc##i = 0.0f; const size_t xr##i = (size_t)min(m0 + i, M - 1) * K;
    ROWS(DECL)
    __global const half* w = WT + nn;
    for (int k = 0; k < K; k += 4) {
        const accv w0 = LOADW(w);
        const accv w1 = LOADW(w + N);
        const accv w2 = LOADW(w + 2 * N);
        const accv w3 = LOADW(w + 3 * N);
        w += 4 * N;
        #define STEP(i) { const float4 a = convert_float4(LOADX4(X, xr##i + k)); \
            acc##i = mad((accv)a.x, w0, acc##i); acc##i = mad((accv)a.y, w1, acc##i); \
            acc##i = mad((accv)a.z, w2, acc##i); acc##i = mad((accv)a.w, w3, acc##i); }
        ROWS(STEP)
    }
    if (n >= N) return;
    const accv bv = (act & 4) ? (accv)(0.0f) : CONVACC(LOADB(b, n));
    #define OUT(i) if (m0 + i < M) STOREY(Y, (size_t)(m0 + i) * ldy + n, epilogue(acc##i + bv, act & 3));
    ROWS(OUT)
}

#if TM == 4 && TN == 8
#define BM (TM * WY)
#define BN (TN * WX)
#define NT (WX * WY)
__kernel __attribute__((reqd_work_group_size(WX, WY, 1)))
void gemm_xwt(__global const storage_t* X, __global const half* WT, __global const storage_t* b,
              __global y_t* Y, const int M, const int N, const int K, const int act,
              const int ldy, const int xo, const int wo, const int yo, const int sx, const int sw, const int sy)
{
    const int z = get_group_id(2);
    X += xo + (size_t)z * sx; WT += wo + (size_t)z * sw; Y += yo + (size_t)z * sy;
    __local float4 xs[BM][KC / 4];
    __local float8 ws[KC][BN / 8];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * WX + tx;
    const int m_base = get_group_id(1) * BM;
    const int n_base = get_group_id(0) * BN;
    float8 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += KC) {
        for (int e = tid; e < BM * (KC / 4); e += NT) {
            const int r = e / (KC / 4), c = e % (KC / 4);
            const int m = min(m_base + r, M - 1);
            const int k = k0 + c * 4;
            xs[r][c] = k < K ? convert_float4(LOADX4(X, (size_t)m * K + k)) : (float4)(0.0f);
        }
        for (int e = tid; e < KC * (BN / 8); e += NT) {
            const int r = e / (BN / 8), c = e % (BN / 8);
            const int k = k0 + r;
            const int n = min(n_base + c * 8, N - 8);
            ws[r][c] = k < K ? vload_half8(0, WT + (size_t)k * N + n) : (float8)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = 0; kk < KC / 4; ++kk) {
            const float8 w0 = ws[kk * 4 + 0][tx], w1 = ws[kk * 4 + 1][tx];
            const float8 w2 = ws[kk * 4 + 2][tx], w3 = ws[kk * 4 + 3][tx];
            float4 a;
            a = xs[ty * 4 + 0][kk]; acc0 = mad((float8)a.x, w0, acc0); acc0 = mad((float8)a.y, w1, acc0); acc0 = mad((float8)a.z, w2, acc0); acc0 = mad((float8)a.w, w3, acc0);
            a = xs[ty * 4 + 1][kk]; acc1 = mad((float8)a.x, w0, acc1); acc1 = mad((float8)a.y, w1, acc1); acc1 = mad((float8)a.z, w2, acc1); acc1 = mad((float8)a.w, w3, acc1);
            a = xs[ty * 4 + 2][kk]; acc2 = mad((float8)a.x, w0, acc2); acc2 = mad((float8)a.y, w1, acc2); acc2 = mad((float8)a.z, w2, acc2); acc2 = mad((float8)a.w, w3, acc2);
            a = xs[ty * 4 + 3][kk]; acc3 = mad((float8)a.x, w0, acc3); acc3 = mad((float8)a.y, w1, acc3); acc3 = mad((float8)a.z, w2, acc3); acc3 = mad((float8)a.w, w3, acc3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int n = n_base + tx * 8;
    if (n >= N) return;
    const float8 bv = (act & 4) ? (float8)(0.0f) : convert_float8(LOADB(b, n));
    const int m0 = m_base + ty * 4;
    if (m0 + 0 < M) STOREY(Y, (size_t)(m0 + 0) * ldy + n, epilogue(acc0 + bv, act & 3));
    if (m0 + 1 < M) STOREY(Y, (size_t)(m0 + 1) * ldy + n, epilogue(acc1 + bv, act & 3));
    if (m0 + 2 < M) STOREY(Y, (size_t)(m0 + 2) * ldy + n, epilogue(acc2 + bv, act & 3));
    if (m0 + 3 < M) STOREY(Y, (size_t)(m0 + 3) * ldy + n, epilogue(acc3 + bv, act & 3));
}
#endif
