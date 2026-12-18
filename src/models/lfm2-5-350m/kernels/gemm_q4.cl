// Batched (M>1) quantized matmul for PREFILL:  out[M,N] = x[M,K] @ dequant(W[N,K])^T
//
// Before this kernel existed, a q4/int8 prompt of M tokens ran as M single-token forwards, so
// every prompt token re-read the whole model from DRAM (prefill ran at decode speed). Here one
// work-item owns a TM x TN register tile (TM prompt rows x TN output channels): every weight it
// dequantizes is reused for TM rows, and every activation it loads is reused for TN channels.
//
// Work-item order: the TOKEN group varies fastest (id % MG), so neighbouring work-items read the
// SAME weight bytes (a broadcast load on both Adreno and Mali) and the weight matrix streams
// from DRAM about once per launch instead of once per token. x (M*K halves, ~120 KB at M=61)
// stays cache resident. No local memory, no barriers, no images, no subgroups: plain OpenCL
// 1.2 + cl_khr_fp16, so it builds on Adreno 6xx, Mali Bifrost/Valhall and PowerVR Rogue.
//
// Two q4 variants, chosen per GPU by src/gemm_q4.cpp (measured, see the prefill report):
//   gemm_q4_t    register tiles, described above. Default on Adreno and PowerVR (Adreno 620:
//                every local-memory shape was 30x+ slower).
//   gemm_q4_lds  local-memory tiles (BM rows x BN channels per work-group, RM x RN per item),
//                compiled only when the host passes -DWANT_LDS (the device has the local
//                memory). Default on Mali, where it is 4-5x faster than gemm_q4_t.
// Within one variant the tile shape changes only the speed: every output is accumulated over k
// in the same order. The two variants round slightly differently (dot of 4 vs fma per k).
//
// Accumulation is fp32 (like the M=1 GEMV path); weights are dequantized to fp32 with their
// block scale folded in. Output is stored as half (round to nearest even), same as the GEMV.
//
// Q4 layout (scripts/quantize_q4.py): W row-major [N, K/2] bytes, low nibble = element 2i,
// high nibble = 2i+1, value = (nibble - 8) * scale[n, k/32] (fp16 scale per 32-wide block).
// Int8 layout (scripts/quantize_weights.py): W row-major [N, K] int8, value = q * scale[n].

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef TM
#define TM 8      // prompt rows per work-item
#endif
#ifndef TN
#define TN 4      // output channels per work-item
#endif

// 8 consecutive q4 weights packed in one little-endian uint: element j = (u >> 4j) & 0xF.
inline float8 q4_unpack8(uint u, float s) {
  const uint8 sh = (uint8)(0u, 4u, 8u, 12u, 16u, 20u, 24u, 28u);
  const uint8 q  = ((uint8)(u) >> sh) & (uint8)(0xFu);
  return (convert_float8(convert_int8(q)) - 8.0f) * s;
}

#ifndef ORDER
#define ORDER 0   // 0: token group fastest (neighbours share weights), 1: channel group fastest (share x)
#endif

__kernel void gemm_q4_t(__global const half*  x,      // [M, K]
                        __global const uchar* Wq,     // [N, K/2]
                        __global const half*  S,      // [N, K/32]
                        __global half*        out,    // [M, N]
                        const int M, const int N, const int K) {
  const int MG  = (M + TM - 1) / TM;
  const int gid = (int)get_global_id(0);
#if ORDER == 0
  const int mg  = gid % MG;
  const int ng  = gid / MG;
#else
  const int NG  = (N + TN - 1) / TN;
  const int ng  = gid % NG;
  const int mg  = gid / NG;
  if (mg >= MG) return;
#endif
  const int m0  = mg * TM;
  const int n0  = ng * TN;
  if (n0 >= N) return;

  const int KB  = K >> 5;          // 32-wide blocks per row
  const int KH  = K >> 1;          // packed bytes per row

  // Row pointers; rows past M are clamped (computed, never stored).
  __global const half* xr[TM];
  #pragma unroll
  for (int t = 0; t < TM; ++t) xr[t] = x + (size_t)min(m0 + t, M - 1) * (size_t)K;

  float acc[TM][TN];
  #pragma unroll
  for (int t = 0; t < TM; ++t) {
    #pragma unroll
    for (int c = 0; c < TN; ++c) acc[t][c] = 0.0f;
  }

  for (int kb = 0; kb < KB; ++kb) {
    uint4 p[TN];
    float s[TN];
    #pragma unroll
    for (int c = 0; c < TN; ++c) {
      const int n = min(n0 + c, N - 1);
      p[c] = vload4(0, (__global const uint*)(Wq + (size_t)n * (size_t)KH + (size_t)kb * 16));
      s[c] = vload_half((size_t)n * (size_t)KB + kb, S);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = (kb << 5) + (j << 3);
      float8 w[TN];
      #pragma unroll
      for (int c = 0; c < TN; ++c) {
        const uint u = (j == 0) ? p[c].s0 : (j == 1) ? p[c].s1 : (j == 2) ? p[c].s2 : p[c].s3;
        w[c] = q4_unpack8(u, s[c]);
      }
      #pragma unroll
      for (int t = 0; t < TM; ++t) {
        const float8 xv = vload_half8(0, xr[t] + k);
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
          acc[t][c] += dot(xv.lo, w[c].lo) + dot(xv.hi, w[c].hi);
        }
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < TM; ++t) {
    const int m = m0 + t;
    if (m < M) {
      #pragma unroll
      for (int c = 0; c < TN; ++c) {
        if (n0 + c < N) vstore_half(acc[t][c], (size_t)m * (size_t)N + n0 + c, out);
      }
    }
  }
}

__kernel void gemm_i8_t(__global const half* x,       // [M, K]
                        __global const char* Wq,      // [N, K]
                        __global const half* S,       // [N]
                        __global half*       out,     // [M, N]
                        const int M, const int N, const int K) {
  const int MG  = (M + TM - 1) / TM;
  const int gid = (int)get_global_id(0);
  const int mg  = gid % MG;
  const int ng  = gid / MG;
  const int m0  = mg * TM;
  const int n0  = ng * TN;
  if (n0 >= N) return;

  __global const half* xr[TM];
  #pragma unroll
  for (int t = 0; t < TM; ++t) xr[t] = x + (size_t)min(m0 + t, M - 1) * (size_t)K;

  float acc[TM][TN];
  #pragma unroll
  for (int t = 0; t < TM; ++t) {
    #pragma unroll
    for (int c = 0; c < TN; ++c) acc[t][c] = 0.0f;
  }

  __global const char* wr[TN];
  #pragma unroll
  for (int c = 0; c < TN; ++c) wr[c] = Wq + (size_t)min(n0 + c, N - 1) * (size_t)K;

  for (int k = 0; k < K; k += 8) {
    float8 w[TN];
    #pragma unroll
    for (int c = 0; c < TN; ++c) w[c] = convert_float8(vload8(0, wr[c] + k));
    #pragma unroll
    for (int t = 0; t < TM; ++t) {
      const float8 xv = vload_half8(0, xr[t] + k);
      #pragma unroll
      for (int c = 0; c < TN; ++c) acc[t][c] += dot(xv.lo, w[c].lo) + dot(xv.hi, w[c].hi);
    }
  }

  float s[TN];
  #pragma unroll
  for (int c = 0; c < TN; ++c) s[c] = vload_half(min(n0 + c, N - 1), S);
  #pragma unroll
  for (int t = 0; t < TM; ++t) {
    const int m = m0 + t;
    if (m < M) {
      #pragma unroll
      for (int c = 0; c < TN; ++c) {
        if (n0 + c < N) vstore_half(acc[t][c] * s[c], (size_t)m * (size_t)N + n0 + c, out);
      }
    }
  }
}

// ─── Tiled variant (local memory) ──────────────────────────────────────────────────────────────
// One work-group computes a BM x BN output tile (BM prompt rows x BN channels) with BM*BN/(RM*RN)
// work-items, each holding an RM x RN register tile. Per 32-wide K block the group stages
//   * x:  BM rows x 32 halves (k-major), shared by all BN channels, and
//   * W:  BN channels x 32 weights, dequantized ONCE to fp32 (scale folded in), shared by all BM rows,
// in local memory. Dequantization is amortized over BM rows instead of TM, and every activation
// and weight is read from DRAM/L2 once per tile. Accumulation stays fp32.
#ifndef BM
#define BM 32
#endif
#ifndef BN
#define BN 64
#endif
#ifndef RM
#define RM 4
#endif
#ifndef RN
#define RN 8
#endif
#define LWM (BM / RM)
#define LWN (BN / RN)
#define LNT (LWM * LWN)

#ifdef WANT_LDS   // host defines this only when the device has the local memory for the tiles
#ifndef KT
#define KT 1      // 32-weight blocks staged per barrier pair
#endif
#ifndef LV
#define LV 0      // 1: float4 reads of the staged tiles (RM, RN multiples of 4); slower on Mali G57
#endif
#define KS32 (32 * KT)

__kernel __attribute__((reqd_work_group_size(LNT, 1, 1)))
void gemm_q4_lds(__global const half*  x,      // [M, K]
                 __global const uchar* Wq,     // [N, K/2]
                 __global const half*  S,      // [N, K/32]
                 __global half*        out,    // [M, N]
                 const int M, const int N, const int K) {
  __local float xl[KS32 * BM];   // [k][row] (fp32: 16-bit local stores are slow on some GPUs)
  __local float wl[KS32 * BN];   // [k][channel]

  const int lid = (int)get_local_id(0);
  const int m0  = (int)get_group_id(0) * BM;   // token tile varies fastest: tiles that share
  const int n0  = (int)get_group_id(1) * BN;   // weights run back to back
  const int tm  = lid % LWM;
  const int tn  = lid / LWM;
  const int KB  = K >> 5;
  const int KH  = K >> 1;

  float acc[RM][RN];
  #pragma unroll
  for (int i = 0; i < RM; ++i) {
    #pragma unroll
    for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;
  }

  for (int kb0 = 0; kb0 < KB; kb0 += KT) {
    const int nkb = min(KT, KB - kb0);
    // Stage x: BM rows x 32*nkb halves, 8 per load.
    for (int e = lid; e < BM * 4 * nkb; e += LNT) {
      const int g  = e % (4 * nkb);          // 8-weight group within the staged span; neighbours
      const int r  = e / (4 * nkb);          // read one row's contiguous halves
      const int k8 = g << 3;
      const int m  = min(m0 + r, M - 1);
      const float8 v = vload_half8(0, x + (size_t)m * (size_t)K + (kb0 << 5) + k8);
      xl[(k8 + 0) * BM + r] = v.s0; xl[(k8 + 1) * BM + r] = v.s1;
      xl[(k8 + 2) * BM + r] = v.s2; xl[(k8 + 3) * BM + r] = v.s3;
      xl[(k8 + 4) * BM + r] = v.s4; xl[(k8 + 5) * BM + r] = v.s5;
      xl[(k8 + 6) * BM + r] = v.s6; xl[(k8 + 7) * BM + r] = v.s7;
    }
    // Stage W: BN channels x 32*nkb weights, 8 weights per item; 4 neighbouring items read one
    // row's 16 contiguous bytes of a block.
    for (int e = lid; e < BN * 4 * nkb; e += LNT) {
      const int j  = e & 3;
      const int c  = (e >> 2) % BN;
      const int bb = (e >> 2) / BN;          // block within the staged span
      const int kb = kb0 + bb;
      const int n  = min(n0 + c, N - 1);
      const uint u = ((__global const uint*)(Wq + (size_t)n * (size_t)KH + (size_t)kb * 16))[j];
      const float s = vload_half((size_t)n * (size_t)KB + kb, S);
      const float8 w = q4_unpack8(u, s);
      const int k = (bb << 5) + (j << 3);
      wl[(k + 0) * BN + c] = w.s0; wl[(k + 1) * BN + c] = w.s1;
      wl[(k + 2) * BN + c] = w.s2; wl[(k + 3) * BN + c] = w.s3;
      wl[(k + 4) * BN + c] = w.s4; wl[(k + 5) * BN + c] = w.s5;
      wl[(k + 6) * BN + c] = w.s6; wl[(k + 7) * BN + c] = w.s7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int kn = nkb << 5;
    #pragma unroll 8
    for (int k = 0; k < kn; ++k) {
      float a[RM], b[RN];
#if LV && (RM % 4 == 0) && (RN % 4 == 0)
      #pragma unroll
      for (int i = 0; i < RM; i += 4) {
        const float4 t = vload4(0, xl + k * BM + tm * RM + i);
        a[i] = t.s0; a[i + 1] = t.s1; a[i + 2] = t.s2; a[i + 3] = t.s3;
      }
      #pragma unroll
      for (int j = 0; j < RN; j += 4) {
        const float4 t = vload4(0, wl + k * BN + tn * RN + j);
        b[j] = t.s0; b[j + 1] = t.s1; b[j + 2] = t.s2; b[j + 3] = t.s3;
      }
#else
      #pragma unroll
      for (int i = 0; i < RM; ++i) a[i] = xl[k * BM + tm * RM + i];
      #pragma unroll
      for (int j = 0; j < RN; ++j) b[j] = wl[k * BN + tn * RN + j];
#endif
      #pragma unroll
      for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  #pragma unroll
  for (int i = 0; i < RM; ++i) {
    const int m = m0 + tm * RM + i;
    if (m < M) {
      #pragma unroll
      for (int j = 0; j < RN; ++j) {
        const int n = n0 + tn * RN + j;
        if (n < N) vstore_half(acc[i][j], (size_t)m * (size_t)N + n, out);
      }
    }
  }
}
#endif  // WANT_LDS
