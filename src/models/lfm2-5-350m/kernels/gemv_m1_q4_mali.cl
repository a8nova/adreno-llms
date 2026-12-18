// Block-32 symmetric Q4 GEMV for decode (M=1), shaped for Arm Mali (Bifrost/Valhall).
//
// Same weight layout as gemv_m1_q4.cl (scripts/quantize_q4.py):
//   W      [N, K/2] bytes, row-major, low nibble = element 2i, high = 2i+1, stored q in 1..15
//   scales [N, K/32] fp16, dequant = (q - 8) * scale
// One 32-weight block is exactly 16 bytes, so a block is ONE uint4 load (buffer) or ONE
// RGBA32UI texel (image). In uint word j of a block, element 8j+i sits at bits 4i..4i+3.
//
// Why a separate kernel for Mali: the Adreno kernel spreads ONE row over all 64 lanes of a
// work-group (2 x 4-byte texels per lane per row) and then tree-reduces through __local
// with 6 barriers. Mali has no dedicated local memory (it is cache-backed) and barriers are
// expensive, so on Mali that reduction costs about as much as the arithmetic. Here a row is
// owned by LPR lanes (1..16) that each walk whole 16-byte blocks, every lane keeps RPL rows
// in flight (independent dequant chains + one activation load shared by RPL rows), and the
// cross-lane sum is a single barrier (or a sub-group reduction).
//
// Compile-time parameters (all required):
//   KB  blocks per row (K/32)            LPR lanes per row          RPL rows per lane group
//   WG  work-group size (multiple of LPR)
//   IMG 1: W read through image2d_t RGBA32UI (texel = block), 0: __global uint4
//   MT  1: "mask trick" dequant (no shifts: x pre-scaled by 16^-i, nibble kept in place)
//   HM  1: 32-term block dot in half precision (fp32 block accumulation), 0: all fp32
//   SG  1: cross-lane sum with sub_group_reduce_add when the sub-group is exactly LPR wide
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#if SG
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#if IMG
__constant sampler_t kSmpQ4M = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#define LOADQ(row, b) read_imageui(Wimg, kSmpQ4M, (int2)((b), (row)))
#define WARG __read_only image2d_t Wimg
#else
#define LOADQ(row, b) Wbuf[(size_t)(row) * KB + (b)]
#define WARG __global const uint4* restrict Wbuf
#endif

#if HM
typedef half8 xv_t;
#define LOADX(i, p) vload8((i), (p))
// Centered in half (q - 8 is exact), so the -8 offset is NOT applied again below.
#define NIB8(w) (convert_half8(((uint8)(w) >> (uint8)(0u, 4u, 8u, 12u, 16u, 20u, 24u, 28u)) & (uint8)(0xFu)) - (half8)8.0h)
#define DOT8(f, xv) ((float)(dot((f).lo, (xv).lo) + dot((f).hi, (xv).hi)))
#elif MT
typedef float8 xv_t;
#define LOADX(i, p) (vload_half8((i), (p)) * (float8)(1.0f, 0.0625f, 0.00390625f, 0.000244140625f, \
                     1.52587890625e-05f, 9.5367431640625e-07f, 5.9604644775390625e-08f, 3.725290298461914e-09f))
#define NIB8(w) convert_float8((uint8)(w) & (uint8)(0xFu, 0xF0u, 0xF00u, 0xF000u, 0xF0000u, 0xF00000u, 0xF000000u, 0xF0000000u))
#define DOT8(f, xv) (dot((f).lo, (xv).lo) + dot((f).hi, (xv).hi))
#else
typedef float8 xv_t;
#define LOADX(i, p) vload_half8((i), (p))
#define NIB8(w) convert_float8(((uint8)(w) >> (uint8)(0u, 4u, 8u, 12u, 16u, 20u, 24u, 28u)) & (uint8)(0xFu))
#define DOT8(f, xv) (dot((f).lo, (xv).lo) + dot((f).hi, (xv).hi))
#endif

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void gemv_q4_mali(__global const half* restrict x,
                  WARG,
                  __global const half* restrict scales,
                  __global half* restrict out,
                  const int N) {
  const int lid  = (int)get_local_id(0);
  const int lane = lid % LPR;
  const int grp  = lid / LPR;
  const int row0 = ((int)get_group_id(0) * (WG / LPR) + grp) * RPL;

  float acc[RPL];
  #pragma unroll
  for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;

  // Rows past N (only in the last group) read row N-1 and are never stored.
  int rows[RPL];
  #pragma unroll
  for (int r = 0; r < RPL; ++r) rows[r] = min(row0 + r, N - 1);

  #pragma unroll 2
  for (int b = lane; b < KB; b += LPR) {
    const __global half* xb = x + b * 32;
    // Activation sum for the -8 offset: sum_i x_i * (q_i - 8) = sum_i x_i q_i - 8 sum_i x_i.
#if HM
    const float sx8 = 0.0f;
#else
    const float8 xr = vload_half8(0, xb) + vload_half8(1, xb) + vload_half8(2, xb) + vload_half8(3, xb);
    const float sx8 = 8.0f * (xr.s0 + xr.s1 + xr.s2 + xr.s3 + xr.s4 + xr.s5 + xr.s6 + xr.s7);
#endif
    const xv_t x0 = LOADX(0, xb), x1 = LOADX(1, xb), x2 = LOADX(2, xb), x3 = LOADX(3, xb);
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
      const uint4 q = LOADQ(rows[r], b);
      const float s = vload_half(rows[r] * KB + b, scales);
      const float d = DOT8(NIB8(q.x), x0) + DOT8(NIB8(q.y), x1) + DOT8(NIB8(q.z), x2) + DOT8(NIB8(q.w), x3);
      acc[r] = fma(d - sx8, s, acc[r]);
    }
  }

#if LPR == 1
  #pragma unroll
  for (int r = 0; r < RPL; ++r)
    if (row0 + r < N) vstore_half(acc[r], 0, out + row0 + r);
#else
#if SG
  if (get_max_sub_group_size() == LPR) {
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
      const float t = sub_group_reduce_add(acc[r]);
      if (lane == 0 && row0 + r < N) vstore_half(t, 0, out + row0 + r);
    }
    return;
  }
#endif
  __local float red[RPL * WG];
  #pragma unroll
  for (int r = 0; r < RPL; ++r) red[r * WG + lid] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = lane; r < RPL; r += LPR) {
    float t = 0.0f;
    const int base = r * WG + grp * LPR;
    #pragma unroll
    for (int i = 0; i < LPR; ++i) t += red[base + i];
    if (row0 + r < N) vstore_half(t, 0, out + row0 + r);
  }
#endif
}

#if !IMG && defined(SWIGLU_ONLY)
// SwiGLU gate+up in one pass (LFM2 MLP: out = silu(w1 x) * (w3 x)), buffer weights only.
// Replaces two GEMV dispatches + silu_mul: x is read once for both matrices and the two
// [N] intermediates never touch memory. g and u are rounded to half before the
// activation, exactly like the unfused path (each GEMV stores half, silu_mul reloads).
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void gemv_q4_mali_swiglu(__global const half* restrict x,
                         __global const uint4* restrict W1, __global const half* restrict S1,
                         __global const uint4* restrict W3, __global const half* restrict S3,
                         __global half* restrict out,
                         const int N) {
  const int lid  = (int)get_local_id(0);
  const int lane = lid % LPR;
  const int grp  = lid / LPR;
  const int row0 = ((int)get_group_id(0) * (WG / LPR) + grp) * RPL;

  float ag[RPL], au[RPL];
  int rows[RPL];
  #pragma unroll
  for (int r = 0; r < RPL; ++r) { ag[r] = 0.0f; au[r] = 0.0f; rows[r] = min(row0 + r, N - 1); }

  for (int b = lane; b < KB; b += LPR) {
    const __global half* xb = x + b * 32;
#if HM
    const float sx8 = 0.0f;
#else
    const float8 xr = vload_half8(0, xb) + vload_half8(1, xb) + vload_half8(2, xb) + vload_half8(3, xb);
    const float sx8 = 8.0f * (xr.s0 + xr.s1 + xr.s2 + xr.s3 + xr.s4 + xr.s5 + xr.s6 + xr.s7);
#endif
    const xv_t x0 = LOADX(0, xb), x1 = LOADX(1, xb), x2 = LOADX(2, xb), x3 = LOADX(3, xb);
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
      const size_t o = (size_t)rows[r] * KB + b;
      const uint4 q1 = W1[o];
      const uint4 q3 = W3[o];
      const float s1 = vload_half(o, S1), s3 = vload_half(o, S3);
      const float d1 = DOT8(NIB8(q1.x), x0) + DOT8(NIB8(q1.y), x1) + DOT8(NIB8(q1.z), x2) + DOT8(NIB8(q1.w), x3);
      const float d3 = DOT8(NIB8(q3.x), x0) + DOT8(NIB8(q3.y), x1) + DOT8(NIB8(q3.z), x2) + DOT8(NIB8(q3.w), x3);
      ag[r] = fma(d1 - sx8, s1, ag[r]);
      au[r] = fma(d3 - sx8, s3, au[r]);
    }
  }

#if LPR > 1
  __local float red[2 * RPL * WG];
  #pragma unroll
  for (int r = 0; r < RPL; ++r) { red[r * WG + lid] = ag[r]; red[(RPL + r) * WG + lid] = au[r]; }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = lane; r < RPL; r += LPR) {
    float tg = 0.0f, tu = 0.0f;
    const int base = r * WG + grp * LPR, base3 = (RPL + r) * WG + grp * LPR;
    #pragma unroll
    for (int i = 0; i < LPR; ++i) { tg += red[base + i]; tu += red[base3 + i]; }
    if (row0 + r < N) {
      const float g = convert_float(convert_half(tg));
      const float u = convert_float(convert_half(tu));
      const float sig = 1.0f / (1.0f + exp(-g));
      vstore_half((g * sig) * u, 0, out + row0 + r);
    }
  }
#else
  #pragma unroll
  for (int r = 0; r < RPL; ++r) {
    if (row0 + r < N) {
      const float g = convert_float(convert_half(ag[r]));
      const float u = convert_float(convert_half(au[r]));
      const float sig = 1.0f / (1.0f + exp(-g));
      vstore_half((g * sig) * u, 0, out + row0 + r);
    }
  }
#endif
}
#endif
