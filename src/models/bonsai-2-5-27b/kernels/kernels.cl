// OpenCL kernels for Ternary-Bonsai-2.5-27B (llama.cpp arch "qwen35", Q2_0 ternary weights).
// Each kernel quotes the llama.cpp b11556 code it implements (paths under the reference repo).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline float rnd16(float x) { return (float)convert_half_rte(x); }

// base-3 digit planes and the int8 dot product of the ternary matmuls (tq_gemv, tq_gemm)
inline uint dig_plane(uint e, uint o, uint P)
{
    const uint de = ((((e * P) & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u;
    const uint dd = ((((o * P) & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u;
    return de | (dd << 8);
}

// Superblock s of row rr in the device layout (main.cpp load_model): the 14 uints of the superblocks of all Nm rows
// start at p = W + s*14*Nm: uints 0..11 as three uint4 planes [3][Nm], uints 12..13 as one uint2 plane [Nm], so a
// lane issues 4 vector loads and a wave reads 1 KB / 512 B contiguous per load.
#define LOAD_SB(w, p, Nm, rr) { const uint4 a_ = vload4((rr), (p)), b_ = vload4((Nm) + (rr), (p)), \
    c_ = vload4(2 * (Nm) + (rr), (p)); const uint2 d_ = vload2(6 * (Nm) + (rr), (p)); \
    w[0] = a_.x; w[1] = a_.y; w[2] = a_.z; w[3] = a_.w; w[4] = b_.x; w[5] = b_.y; w[6] = b_.z; w[7] = b_.w; \
    w[8] = c_.x; w[9] = c_.y; w[10] = c_.z; w[11] = c_.w; w[12] = d_.x; w[13] = d_.y; }

// 4 unsigned digit bytes x 4 signed int8 activations (OpenCL 3.0 integer dot product; a plain
// char4 version spilled and ran ~150x slower on the Adreno 840)
#define dot4(dg, a) dot_4x8packed_us_int((dg), (a))


// ---------------------------------------------------------------------------------------------
// Hadamard input transform + Q8_0 activation quantization (one work-group per 1024-block).
// src/llama-graph.cpp build_hadamard_input: x' = FWHT_1024(signs * perm(x)); the CPU matmul then
// quantizes x' to Q8_0 (ggml-cpu/arch/x86/quants.c quantize_row_q8_0):
//   d = amax / 127; y.d = fp16(d); id = amax ? 127/amax : 0; q = round_nearest_even(x * id)
// FWHT (ggml-cpu/ops.cpp ggml_compute_forward_fwht): dst = x * (1/sqrt(n)); then for len = 1..n/2:
//   u = dst[i], v = dst[i+len]; dst[i] = u + v; dst[i+len] = u - v
// perm (prism gdn_v_grouped, ssm_out input): out[hd + 128*(rep + 3*nk)] = x[hd + 128*(nk + 16*rep)]
// Outputs per 32-block: q (int8 x 32), qd (fp16-rounded scale as float), qsum (sum of q).
// ---------------------------------------------------------------------------------------------
//@@ program
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void had_quant(__global const float* x, int x_off, __global const float* signs, int s_off, int perm,
               __global char* q, __global float* qd, __global int* qsum, int K)
{
    __local float buf[1024];
    __local float red[256];
    __local int ired[256];
    const int t = get_local_id(0);
    const int base = get_group_id(0) * 1024;   // rows of width K are contiguous (batched prefill)
    const int row = base / K, rbase = row * K, lbase = base - rbase;
    // lane t loads elements 4t..4t+3 into registers
    float r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int dst = lbase + 4 * t + k;
        int src = dst;
        if (perm) {
            const int hd = dst & 127, hh = dst >> 7;
            const int nk = hh / 3, rep = hh - 3 * nk;
            src = hd + 128 * (nk + 16 * rep);
        }
        r[k] = (x[x_off + rbase + src] * signs[s_off + dst]) * (1.0f / 32.0f);
    }
    // FWHT as radix-4 stages: stage L (1, 4, 16, 64, 256) does the radix-2 levels len = L and len = 2L on the
    // lane's 4 elements i0 + {0, L, 2L, 3L}: the same additions and subtractions on the same pairs as the
    // radix-2 loop, so bit-identical, with 5 barriers instead of 10
#pragma unroll
    for (int sh = 0; sh < 10; sh += 2) {
        const int L = 1 << sh, i0 = ((t >> sh) << (sh + 2)) + (t & (L - 1));
        if (sh) {
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int k = 0; k < 4; ++k) r[k] = buf[i0 + k * L];
        }
        const float a1 = r[0] + r[1], b1 = r[0] - r[1], c1 = r[2] + r[3], d1 = r[2] - r[3];
        r[0] = a1 + c1; r[2] = a1 - c1; r[1] = b1 + d1; r[3] = b1 - d1;
        for (int k = 0; k < 4; ++k) buf[i0 + k * L] = r[k];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // lane t owns elements 4t..4t+3; a Q8_0 block of 32 is lanes 8b..8b+7
    const float4 v = vload4(t, buf);
    red[t] = fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w)));
    barrier(CLK_LOCAL_MEM_FENCE);
    const int b0 = t & ~7;
    float amax = red[b0];
    for (int m = 1; m < 8; ++m) amax = fmax(amax, red[b0 + m]);
    const float d = amax / 127.0f;
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    const int4 qi = convert_int4(rint(v * id));
    vstore4(convert_char4(qi), 0, q + base + 4 * t);
    ired[t] = qi.x + qi.y + qi.z + qi.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    if ((t & 7) == 0) {
        int s = 0;
        for (int m = 0; m < 8; ++m) s += ired[t + m];
        const int qb = (base >> 5) + (t >> 3);
        qsum[qb] = s;
        qd[qb] = rnd16(d);
    }
}

// Inverse transform after the token-embedding lookup (src/llama-graph.cpp build_inp_embd with the
// prism inverse table): e = signs * FWHT_1024(z).
//@@ program
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void had_inv(__global const float* z, __global const float* signs, int s_off, __global float* out, int n)
{
    __local float buf[1024];
    const int t = get_local_id(0);
    const int base = get_group_id(0) * 1024;
    const int sb = s_off + (base - (base / n) * n) - base;
    for (int e = t; e < 1024; e += 256) buf[e] = z[base + e] * (1.0f / 32.0f);
    for (int len = 1; len < 1024; len <<= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = t; p < 512; p += 256) {
            const int i = ((p / len) * 2 * len) + (p & (len - 1));
            const float u = buf[i], v = buf[i + len];
            buf[i] = u + v;
            buf[i + len] = u - v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int e = t; e < 1024; e += 256) out[base + e] = buf[e] * signs[sb + base + e];
}

// Decode-step embedding on the GPU: the packed latent row of token tok[slot] (the same base-3 superblocks as
// the host lookup in main.cpp: weight (digit-1)*d per 64-block), then the inverse transform as had_inv.
// One work-group per 1024-block of the 5120-wide row.
//@@ program
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embed_inv(__global const uchar* E, __global const int* tok, int slot, __global const float* signs, int s_off,
               __global float* out, int n, int o_off)
{
    out += o_off;
    __local float buf[1024];
    const int t = get_local_id(0);
    const int base = get_group_id(0) * 1024;
    __global const uchar* row = E + (uint)tok[slot] * (uint)(n / 256 * 56);
    for (int e = t; e < 1024; e += 256) {
        const int i = base + e, sb = i >> 8, k = (i >> 6) & 3, j = i & 63;
        __global const uchar* p = row + sb * 56;
        const float d = vload_half(0, (__global const half*)(p + 52 + 2 * (k >> 1)));
        uint b, di;
        if (j < 60) { const int m = j >> 2; const int u = m / 5; di = m - 5 * u; b = p[12 * k + 4 * u + (j & 3)]; }
        else { di = j - 60; b = p[48 + k]; }
        const uint P = di == 0 ? 1u : di == 1 ? 3u : di == 2 ? 9u : di == 3 ? 27u : 81u;
        const float z = (float)((int)((((b * P) & 255u) * 3u) >> 8) - 1) * d;
        buf[e] = z * (1.0f / 32.0f);
    }
    for (int len = 1; len < 1024; len <<= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = t; p < 512; p += 256) {
            const int i = ((p / len) * 2 * len) + (p & (len - 1));
            const float u = buf[i], v = buf[i + len];
            buf[i] = u + v;
            buf[i + len] = u - v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int e = t; e < 1024; e += 256) out[base + e] = buf[e] * signs[s_off + base + e];
}

// Greedy argmax of the logits on the GPU (ties to the lowest id, like the host loop it replaces).
// Stage 1: each group of 256 keeps its best over a strided range; stage 2 (one group) writes tok[slot].
//@@ program
#define AMAX_PAIR(v, i) { const float v_ = (v); const int i_ = (i); if (v_ > bv || (v_ == bv && i_ < bi)) { bv = v_; bi = i_; } }
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void argmax1(__global const float* x, int n, __global float* pv, __global int* pi, int x_off)
{
    x += x_off;
    __local float lv[256];
    __local int li[256];
    const int t = get_local_id(0), gs = get_global_size(0);
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = get_global_id(0); i < n; i += gs) AMAX_PAIR(x[i], i)
    lv[t] = bv; li[t] = bi;
    for (int st = 128; st > 0; st >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t < st) { AMAX_PAIR(lv[t + st], li[t + st]) lv[t] = bv; li[t] = bi; }
    }
    if (t == 0) { pv[get_group_id(0)] = bv; pi[get_group_id(0)] = bi; }
}
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void argmax2(__global const float* pv, __global const int* pi, int ng, __global int* tok, int slot)
{
    __local float lv[256];
    __local int li[256];
    const int t = get_local_id(0);
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = t; i < ng; i += 256) AMAX_PAIR(pv[i], pi[i])
    lv[t] = bv; li[t] = bi;
    for (int st = 128; st > 0; st >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t < st) { AMAX_PAIR(lv[t + st], li[t + st]) lv[t] = bv; li[t] = bi; }
    }
    if (t == 0) tok[slot] = bi;
}

// ---------------------------------------------------------------------------------------------
// Ternary GEMV: y[r] (+)= sum_b d_w[r,b] * (d_a0 * isum0 + d_a1 * isum1)
// (ggml-cpu/quants.c ggml_vec_dot_q2_0_q8_0: per Q2_0 block of 64, two Q8_0 halves of 32)
// Weights in the port's base-3 superblocks (convert.py): row r = K/256 superblocks of 14 uints:
//   uints 3k..3k+2 = Q2_0 block k (digit plane i of uint u = weights 4*(5u+i)..+3),
//   uint 12 = tail bytes (byte k: digits 0..3 = weights 60..63 of block k), uint 13 = 2 fp16 d (blocks 0,1 / 2,3).
// digit_i(byte) = (((byte * 3^i) & 255) * 3) >> 8, code - 1 = weight / d; with S = sum digit*q,
// isum = S - sum q.  Work-group 64 = 4 row groups x 16 lanes; each row group does 4 rows.
// ---------------------------------------------------------------------------------------------
//@@ program
// Digit planes by a chain: with t_0 = byte and t_{i+1} = (3 t_i) & 255 (= byte * 3^(i+1) mod 256), digit_i =
// (3 t_i) >> 8, the same integers as dig_plane without its multiply by 3^i.  te/to hold the even/odd bytes in
// 16-bit lanes; plane = even digits at bytes 0,2 | odd digits at bytes 1,3.
#define DIG_STEP(pl, te, to) { const uint ue_ = (te) * 3u, uo_ = (to) * 3u; \
    pl = ((ue_ >> 8) & 0x00030003u) | (uo_ & 0x03000300u); te = ue_ & 0x00FF00FFu; to = uo_ & 0x00FF00FFu; }
// S over weights 20u..20u+19 (one uint of a block) against activation uints a[5u..5u+4]
inline int dot_uint(uint w, uint a0, uint a1, uint a2, uint a3, uint a4)
{
    uint te = w & 0x00FF00FFu, to = (w >> 8) & 0x00FF00FFu, p0, p1, p2, p3, p4;
    DIG_STEP(p0, te, to) DIG_STEP(p1, te, to) DIG_STEP(p2, te, to) DIG_STEP(p3, te, to) DIG_STEP(p4, te, to)
    return dot4(p0, a0) + dot4(p1, a1) + dot4(p2, a2) + dot4(p3, a3) + dot4(p4, a4);
}

// Split-K GEMV over the superblock-major weight planes (main.cpp reorders each tensor at load, LOAD_SB):
//   the lanes of a wave (consecutive rows) read consecutive uint4 / uint2.  One row per work-item; group (gx, gy) covers rows gx*64.. and the
//   superblocks [gy*sps, (gy+1)*sps); partial sums go to part[gy*N + r] (tq_reduce adds them).
inline float tq_block(uint w0, uint w1, uint w2, uint tl, float dw, __local const uint* a,
                      float da0, float da1, int qs0, int qs1)
{
    const uint4 A0 = vload4(0, a), A1 = vload4(1, a), A2 = vload4(2, a), A3 = vload4(3, a);
    uint te1 = w1 & 0x00FF00FFu, to1 = (w1 >> 8) & 0x00FF00FFu, q0, q1, q2, q3, q4;
    DIG_STEP(q0, te1, to1) DIG_STEP(q1, te1, to1) DIG_STEP(q2, te1, to1) DIG_STEP(q3, te1, to1) DIG_STEP(q4, te1, to1)
    const int s0 = dot_uint(w0, A0.x, A0.y, A0.z, A0.w, A1.x)
                 + dot4(q0, A1.y) + dot4(q1, A1.z) + dot4(q2, A1.w);
    const uint te = tl | ((tl * 9u) << 16), to = (tl * 3u) | ((tl * 27u) << 16);
    const uint tdg = (((((te & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u))
                   | (((((to & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u) << 8);
    const int s1 = dot4(q3, A2.x) + dot4(q4, A2.y)
                 + dot_uint(w2, A2.z, A2.w, A3.x, A3.y, A3.z) + dot4(tdg, A3.w);
    return dw * (da0 * (float)(s0 - qs0) + da1 * (float)(s1 - qs1));
}

// The superblock's activations (64 uints + 8 scales + 8 sums) are staged in local memory by the
// group each step: buffers have no L1 here, and 64 lanes reading the same words from L2 was the
// bottleneck (same fix took tq_gemm from 2.6 to 0.66 ms per call).
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void tq_gemv(__global const uint* W, uint w_off, __global const uint* W2, uint w2_off, int N1, int N, int sps, int s_total,
             __global const uint* q, __global const float* qd, __global const int* qsum,
             __global float* part)
{
    __local uint la[64];
    __local float lqd[8];
    __local int lqs[8];
    const int r = get_global_id(0), lid = get_local_id(0);
    const int gy = get_group_id(1);
    const int s_beg = gy * sps, s_end = min(s_beg + sps, s_total);
    // rows [0, N1) come from W, rows [N1, N) from W2 (two matrices with the same K in one launch)
    const int sec = r >= N1, Nm = sec ? N - N1 : N1, rr = sec ? r - N1 : r;
    __global const uint* Wb = sec ? W2 + w2_off : W + w_off;
    float acc = 0.f;
    for (int s = s_beg; s < s_end; ++s) {
        __global const uint* p = Wb + (uint)(s * 14) * (uint)Nm;
        uint w[14];
        LOAD_SB(w, p, Nm, rr)
        barrier(CLK_LOCAL_MEM_FENCE);
        la[lid] = q[s * 64 + lid];
        if (lid < 8) { lqd[lid] = qd[s * 8 + lid]; lqs[lid] = qsum[s * 8 + lid]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float2 dp = convert_float2(as_half2(w[13]));   // blocks 0,1 share dp.x; blocks 2,3 dp.y
        acc += tq_block(w[0], w[1], w[2], w[12] & 255u, dp.x, la, lqd[0], lqd[1], lqs[0], lqs[1]);
        acc += tq_block(w[3], w[4], w[5], (w[12] >> 8) & 255u, dp.x, la + 16, lqd[2], lqd[3], lqs[2], lqs[3]);
        acc += tq_block(w[6], w[7], w[8], (w[12] >> 16) & 255u, dp.y, la + 32, lqd[4], lqd[5], lqs[4], lqs[5]);
        acc += tq_block(w[9], w[10], w[11], w[12] >> 24, dp.y, la + 48, lqd[6], lqd[7], lqs[6], lqs[7]);
    }
    part[gy * N + r] = acc;
}

//@@ program
// Batched (prefill) version of tq_gemv: the same weights against TB tokens' Q8_0 activations
// (rows of K int8 at q + t*K), digits decoded once per block and reused for every token.  Same
// per-block float expression and order as tq_gemv, so results equal TB separate GEMVs.
// part[(gy*nt + t)*N + r] for t < nt; activations of tokens nt..TB-1 are ignored garbage.
#ifndef TB
#define TB 8
#endif
inline uint dg_tail(uint tl)
{
    const uint te = tl | ((tl * 9u) << 16), to = (tl * 3u) | ((tl * 27u) << 16);
    return (((((te & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u)) | (((((to & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u) << 8);
}
inline int dot8v(uint8 D, uint8 A)
{
    return dot4(D.s0, A.s0) + dot4(D.s1, A.s1) + dot4(D.s2, A.s2) + dot4(D.s3, A.s3)
         + dot4(D.s4, A.s4) + dot4(D.s5, A.s5) + dot4(D.s6, A.s6) + dot4(D.s7, A.s7);
}
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void tq_gemm(__global const uint* W, uint w_off, __global const uint* W2, uint w2_off, int N1, int N, int sps, int s_total, int nt, int K,
             __global const uint* q, __global const float* qd, __global const int* qsum,
             __global float* part)
{
    // one superblock (256 weights) of activations for the TB tokens, staged in local memory per step
    __local uint la[TB * 64];
    __local float lqd[TB * 8];
    __local int lqs[TB * 8];
    const int r = get_global_id(0), lid = get_local_id(0);
    const int gy = get_group_id(1);
    const int s_beg = gy * sps, s_end = min(s_beg + sps, s_total);
    const int KU = K >> 2, KB = K >> 5;
    const int lt = lid >> 3, lp = lid & 7;   // staging: lane -> (token, eighth of the superblock); TB == 8
    // rows [0, N1) come from W, rows [N1, N) from W2 (two matrices with the same K in one launch)
    const int sec = r >= N1, Nm = sec ? N - N1 : N1, rr = sec ? r - N1 : r;
    __global const uint* Wb = sec ? W2 + w2_off : W + w_off;
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.f;
    for (int s = s_beg; s < s_end; ++s) {
        __global const uint* p = Wb + (uint)(s * 14) * (uint)Nm;
        uint w[14];
        LOAD_SB(w, p, Nm, rr)
        barrier(CLK_LOCAL_MEM_FENCE);
        vstore8(vload8(0, q + lt * KU + s * 64 + lp * 8), 0, la + lt * 64 + lp * 8);
        lqd[lid] = qd[lt * KB + s * 8 + lp];
        lqs[lid] = qsum[lt * KB + s * 8 + lp];
        barrier(CLK_LOCAL_MEM_FENCE);
        const float dwv[4] = {convert_float(as_half2(w[13]).x), convert_float(as_half2(w[13]).x),
                              convert_float(as_half2(w[13]).y), convert_float(as_half2(w[13]).y)};
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint w0 = w[3 * kb], w1 = w[3 * kb + 1], w2 = w[3 * kb + 2];
            const uint e0 = w0 & 0x00FF00FFu, o0 = (w0 >> 8) & 0x00FF00FFu;
            const uint e1 = w1 & 0x00FF00FFu, o1 = (w1 >> 8) & 0x00FF00FFu;
            const uint e2 = w2 & 0x00FF00FFu, o2 = (w2 >> 8) & 0x00FF00FFu;
            const uint8 D0 = (uint8)(dig_plane(e0, o0, 1u), dig_plane(e0, o0, 3u), dig_plane(e0, o0, 9u),
                                     dig_plane(e0, o0, 27u), dig_plane(e0, o0, 81u), dig_plane(e1, o1, 1u),
                                     dig_plane(e1, o1, 3u), dig_plane(e1, o1, 9u));
            const uint8 D1 = (uint8)(dig_plane(e1, o1, 27u), dig_plane(e1, o1, 81u), dig_plane(e2, o2, 1u),
                                     dig_plane(e2, o2, 3u), dig_plane(e2, o2, 9u), dig_plane(e2, o2, 27u),
                                     dig_plane(e2, o2, 81u), dg_tail((w[12] >> (8 * kb)) & 255u));
            const float dw = dwv[kb];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                __local const uint* a = la + t * 64 + kb * 16;
                const int s0 = dot8v(D0, vload8(0, a)), s1 = dot8v(D1, vload8(1, a));
                const int qi = t * 8 + 2 * kb;
                acc[t] += dw * (lqd[qi] * (float)(s0 - lqs[qi]) + lqd[qi + 1] * (float)(s1 - lqs[qi + 1]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t)
        if (t < nt) part[(gy * nt + t) * N + r] = acc[t];
}

//@@ program
// y[t*N + r] = (accumulate ? y : 0) + sum over splits k of part[(k*nt + t)*N + r]   (t = token of the batch)
// rows [N1, N) go to y2[t*(N-N1) + r-N1] (a paired launch)
__kernel void tq_reduce(__global const float* part, int N, int splits, __global float* y, int y_off, int accumulate,
                        int nt, __global float* y2, int N1)
{
    const int r = get_global_id(0), t = get_global_id(1);
    if (r >= N) return;
    float s = 0.f;
    for (int k = 0; k < splits; ++k) s += part[(k * nt + t) * N + r];
    __global float* yy = r < N1 ? y : y2;
    const int yi = r < N1 ? y_off + t * N1 + r : t * (N - N1) + (r - N1);
    if (accumulate) s += yy[yi];
    yy[yi] = s;
}

// ---------------------------------------------------------------------------------------------
// RMSNorm (ggml-cpu/ops.cpp ggml_compute_forward_rms_norm_f32): mean = sum(x^2)/n;
// scale = 1/sqrtf(mean + eps); y = x * scale; then build_norm multiplies by the weight.
// mode 0: y = (x*scale)*w; mode 1 (models.h build_gdn_l2_norm): y = (x*scale) * post (eps = eps/n);
// mode 2 (qwen35.cpp build_norm_gated): y = ((x*scale)*w) * silu(z).  One work-group per row.
// ---------------------------------------------------------------------------------------------
//@@ program
// sum of red[0..255] in exactly the order of the halving tree (st = 128, 64, ..., 1: red[i] += red[i + st]),
// with 3 levels per step and 3 barriers instead of 9 (red must not be written again without a barrier).
// F8(p, s): the 3 tree levels over p[0], p[s], ..., p[7s].
#define F8(p, s) ((((p)[0] + (p)[4 * (s)]) + ((p)[2 * (s)] + (p)[6 * (s)])) + \
                  (((p)[(s)] + (p)[5 * (s)]) + ((p)[3 * (s)] + (p)[7 * (s)])))
inline float tree256(__local float* red, int t, float s)
{
    red[t] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t < 32) red[t] = F8(red + t, 32);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t < 4) red[t] = F8(red + t, 4);
    barrier(CLK_LOCAL_MEM_FENCE);
    return (red[0] + red[2]) + (red[1] + red[3]);
}
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rmsnorm(__global const float* x, int x_off, int x_stride, __global float* y, int y_off, int y_stride,
             int n, __global const float* w, int w_off, float eps, int mode, float post,
             __global const float* z, int z_off)
{
    __local float red[256];
    const int t = get_local_id(0), row = get_group_id(0);
    __global const float* xr = x + x_off + row * x_stride;
    float s = 0.f;
    for (int i = t; i < n; i += 256) s += xr[i] * xr[i];
    const float mean = tree256(red, t, s) / (float)n;
    const float scale = 1.0f / sqrt(mean + eps);
    __global float* yr = y + y_off + row * y_stride;
    for (int i = t; i < n; i += 256) {
        float v = xr[i] * scale;
        if (mode == 0) v = v * w[w_off + i];
        else if (mode == 1) v = v * post;
        else {
            const float zz = z[z_off + row * n + i];
            v = (v * w[w_off + i]) * (zz / (1.0f + exp(-zz)));
        }
        yr[i] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// ssm_alpha / ssm_beta projections (F32 weights [5120, 48], un-rotated input) and their epilogue
// (qwen35.cpp build_layer_attn_linear): beta = sigmoid(h @ ssm_beta);
// g = softplus(h @ ssm_alpha + ssm_dt) * ssm_a; softplus(x) = x > 20 ? x : logf(1 + expf(x)).
// One work-group of 64 per output (groups 0..47 alpha, 48..95 beta).
// ---------------------------------------------------------------------------------------------
//@@ program
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void ab_proj(__global const float* h, int h_off, int n, __global const float* Wa, uint wa_off,
             __global const float* Wb, uint wb_off, __global const float* dtb, uint dt_off,
             __global const float* sa, uint sa_off, int nh, __global float* g_out, __global float* beta_out, int gb_off)
{
    // 2D: dim 1 = token row (h at row * h_off, outputs at row * gb_off)
    __local float red[64];
    const int t = get_local_id(0), o = get_group_id(0), row = get_group_id(1);
    const int isb = o >= nh;
    h += row * h_off;
    gb_off *= row;
    const int r = isb ? o - nh : o;
    __global const float* wr = isb ? Wb + wb_off + (uint)r * n : Wa + wa_off + (uint)r * n;
    float s = 0.f;
    for (int i = t; i < n; i += 64) s += h[i] * wr[i];
    red[t] = s;
    for (int st = 32; st > 0; st >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t < st) red[t] += red[t + st];
    }
    if (t == 0) {
        const float v = red[0];
        if (isb) beta_out[gb_off + r] = 1.0f / (1.0f + exp(-v));
        else {
            const float a = v + dtb[dt_off + r];
            const float sp = a > 20.0f ? a : log(1.0f + exp(a));
            g_out[gb_off + r] = sp * sa[sa_off + r];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Causal conv1d over [3 cached inputs | new input] + SiLU (ggml-cpu/ops.cpp ssm_conv:
// sumf += s[i0 + i1*ncs] * c[i0 + i1*nc], i0 = 0..3), state keeps the last 3 inputs per channel.
// ---------------------------------------------------------------------------------------------
//@@ program
// state_out may be state (in place) or another buffer (speculative steps keep the state before the token)
// T tokens in order (x and out rows of nc); the state after the last token goes to state_out (may be state);
// snap: the state after token t < T-1 also goes to sx0/sx1/sx2 (speculative verify keeps every step's state)
__kernel void conv_silu(__global const float* x, __global const float* state, __global const float* w, uint w_off,
                        __global float* out, int nc, int T, __global float* state_out, int snap,
                        __global float* sx0, __global float* sx1, __global float* sx2)
{
    const int c = get_global_id(0);
    if (c >= nc) return;
    float s0 = state[3 * c], s1 = state[3 * c + 1], s2 = state[3 * c + 2];
    __global const float* wc = w + w_off + 4 * c;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int t = 0; t < T; ++t) {
        const float xn = x[t * nc + c];
        float s = 0.f;
        s += s0 * w0; s += s1 * w1; s += s2 * w2; s += xn * w3;
        out[t * nc + c] = s / (1.0f + exp(-s));
        s0 = s1; s1 = s2; s2 = xn;
        if (snap && t < T - 1) {
            __global float* so = t == 0 ? sx0 : t == 1 ? sx1 : sx2;
            so[3 * c] = s0; so[3 * c + 1] = s1; so[3 * c + 2] = s2;
        }
    }
    state_out[3 * c] = s0; state_out[3 * c + 1] = s1; state_out[3 * c + 2] = s2;
}

// ---------------------------------------------------------------------------------------------
// Gated delta net, one token (ggml-cpu/ops.cpp ggml_compute_forward_gated_delta_net):
//   S *= exp(g); kv_j = sum_i S[i][j] k_i; delta_j = (v_j - kv_j) * beta;
//   S[i][j] += k_i * delta_j; o_j = sum_i S[i][j] q_i * scale  (scale = 1/sqrt(128))
// v head h uses q/k head h % 16 (ggml_repeat_4d tiling). State fp32 S[h][i][j].
// Columns j are independent: work-group 128 = 32 columns x 4 row chunks of 32 (each lane keeps 32 state
// values); 4 groups per head.
// ---------------------------------------------------------------------------------------------
//@@ program
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void gdn_step(__global const float* qkv, __global const float* g, __global const float* beta,
              __global float* S, __global float* out, int nkh, float scale, int qkv_stride, int T, int o_stride,
              int verify, __global const float* Rin, __global float* Rout, int nr)
{
    // T tokens in order with the state in registers, S read once.
    // verify == 0: the state after the last token back to S.
    // verify == 1 (speculative verify, exact replay instead of state snapshots): first replay the nr tokens the
    // previous verify accepted from its replay record Rin (k, v, g, beta per token: the same loop body, so the same
    // float ops) and write that committed state to S (nr > 0); then the T new tokens, recording them into Rout,
    // without writing their states (the next verify replays the accepted ones).
    // token t: q/k/v at t * qkv_stride, g/beta at t * 64, out at t * o_stride
    // record of token t: k [nkh*128] at t*rs, v [nvh*128] at t*rs + nkh*128, g, beta [64 each] after them
    __local float qs[128], ks[128], part[4 * 32];
    const int lid = get_local_id(0), h = get_group_id(0) >> 2, nvh = get_num_groups(0) >> 2;
    const int jl = lid & 31, j = (get_group_id(0) & 3) * 32 + jl, ic = lid >> 5;
    const int kh = h % nkh;
    const int vo = nkh * 128, go = vo + nvh * 128, rs = go + 128;
    const uint so = (uint)h * 16384u + (uint)(ic * 32) * 128u + j;
    __global float* Sh = S + so;
    float s[32];
#pragma unroll
    for (int ii = 0; ii < 32; ++ii) s[ii] = Sh[ii * 128];
    const int nrv = verify ? nr : 0;
    for (int t = 0; t < nrv + T; ++t) {
        const int rp = t < nrv, tn = t - nrv;
        __global const float* qt = qkv + tn * qkv_stride;
        __global const float* rt = Rin + t * rs;
        if (t) barrier(CLK_LOCAL_MEM_FENCE);
        if (!rp) qs[lid] = qt[kh * 128 + lid];
        ks[lid] = rp ? rt[kh * 128 + lid] : qt[nkh * 128 + kh * 128 + lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        const float gv = rp ? rt[go + h] : g[tn * 64 + h], bt = rp ? rt[go + 64 + h] : beta[tn * 64 + h];
        const float eg = exp(gv);
        const float vj = rp ? rt[vo + h * 128 + j] : qt[2 * nkh * 128 + h * 128 + j];
        if (verify && !rp) {   // record the new token for the next verify's replay
            __global float* wt = Rout + tn * rs;
            if (h < nkh && (get_group_id(0) & 3) == 0) wt[h * 128 + lid] = ks[lid];
            if (ic == 0) wt[vo + h * 128 + j] = vj;
            if (lid == 0 && (get_group_id(0) & 3) == 0) { wt[go + h] = gv; wt[go + 64 + h] = bt; }
        }
        float kv = 0.f;
#pragma unroll
        for (int ii = 0; ii < 32; ++ii) {
            s[ii] = s[ii] * eg;
            kv += s[ii] * ks[ic * 32 + ii];
        }
        part[ic * 32 + jl] = kv;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float kvj = part[jl] + part[32 + jl] + part[64 + jl] + part[96 + jl];
        const float delta = (vj - kvj) * bt;
        float o = 0.f;
#pragma unroll
        for (int ii = 0; ii < 32; ++ii) {
            s[ii] += ks[ic * 32 + ii] * delta;
            o += s[ii] * qs[ic * 32 + ii];
        }
        if (rp) {
            if (t == nrv - 1) {
#pragma unroll
                for (int ii = 0; ii < 32; ++ii) Sh[ii * 128] = s[ii];
            }
            continue;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        part[ic * 32 + jl] = o;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ic == 0) out[tn * o_stride + h * 128 + j] = (part[jl] + part[32 + jl] + part[64 + jl] + part[96 + jl]) * scale;
    }
    if (!verify) {
#pragma unroll
        for (int ii = 0; ii < 32; ++ii) Sh[ii * 128] = s[ii];
    }
}

// ---------------------------------------------------------------------------------------------
// NeoX-style rope on the first n_rot=64 dims of each head (ggml rope_multi, text positions: all
// sections use the same position, so cache[2i] = cos(p * base^(-2i/64)) built on the host as
// ggml_mrope_cache_init does). Pairs (x[i], x[i+32]): x0' = x0 c - x1 s, x1' = x0 s + x1 c.
// ---------------------------------------------------------------------------------------------
//@@ program
// 2D: dim 1 = token row r (x at r * x_off, position pos0 + r: cs at cs_off + r * cs_step)
__kernel void rope(__global float* x, int x_off, int head_stride, int nheads, __global const float* cs, int cs_off, int cs_step)
{
    const int id = get_global_id(0), r = get_global_id(1);
    if (id >= nheads * 32) return;
    const int hd = id >> 5, i = id & 31;
    cs_off += r * cs_step;
    __global float* p = x + r * x_off + hd * head_stride;
    const float c = cs[cs_off + 2 * i], s = cs[cs_off + 2 * i + 1];
    const float x0 = p[i], x1 = p[i + 32];
    p[i] = x0 * c - x1 * s;
    p[i + 32] = x0 * s + x1 * c;
}

// K and V of one token into the fp16 caches (llama-kv-cache cpy to F16, round to nearest even)
// 2D: dim 1 = token row r at position pos + r, inputs at r * kv_off
//@@ program
__kernel void kv_store(__global const float* k, __global const float* v, __global half* kc, __global half* vc,
                       int pos, int n, int kv_off)
{
    const int r = get_global_id(1);
    k += r * kv_off; v += r * kv_off; pos += r;
    const int i = get_global_id(0);
    if (i >= n) return;
    vstore_half_rte(k[i], pos * n + i, kc);
    vstore_half_rte(v[i], pos * n + i, vc);
}

// ---------------------------------------------------------------------------------------------
// Attention for one query token, one work-group (256 = head dim) per q head; kv head = h / 6.
// Scores s = (q . k_t) * scale.  Then, as ggml-cpu/ops.cpp flash attention:
//  fp16acc = 1 (one_chunk path: decode and batches < 64 tokens): q rounded to fp16; online softmax
//    with the V accumulator in fp16: if s > M { M = s; ms = expf(Mold - M); VKQ16 *= ms }
//    else vs = expf(s - M); VKQ16 += v * vs (fp16); S = S*ms + vs; out = VKQ / S
//  fp16acc = 0 (tiled path, batches >= 64 tokens): fp32 softmax and fp32 accumulation.
// Then qwen35.cpp build_layer_attn: out *= sigmoid(gate).
// ---------------------------------------------------------------------------------------------
//@@ program
// Scores go to a global scratch row per head (sc_g + h * sc_stride, sc_stride = the context), not local
// memory: 4096 floats was 16 KB of local, so local capped the context at 4096. Same values, same op order.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn(__global const float* qf, __global const half* kc, __global const half* vc, int n_kv,
          int n_head_kv, int group, float scale, int fp16acc, __global float* out, int q_off, int o_off,
          __global float* sc_g, int sc_stride)
{
    // 2D: dim 1 = query row r (causal: it sees n_kv + r keys), q at r * q_off, out at r * o_off
    const int r = get_group_id(1);
    qf += r * q_off; out += r * o_off; n_kv += r;
    __local float qv[256];
    __local float red[256];
    const int t = get_local_id(0), h = get_group_id(0);
    __global float* sc = sc_g + ((size_t)r * get_num_groups(0) + h) * sc_stride;   // one score row per (row, head)
    const int kvh = h / group;
    const int kvs = n_head_kv * 256;
    float qx = qf[h * 512 + t];
    if (fp16acc) qx = rnd16(qx);
    qv[t] = qx;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    for (int p = t; p < n_kv; p += 256) {
        __global const half* kr = kc + p * kvs + kvh * 256;
        float s = 0.f;
        for (int d = 0; d < 256; d += 4) {
            const float4 kk = vload_half4(0, kr + d);
            s += qv[d] * kk.x + qv[d + 1] * kk.y + qv[d + 2] * kk.z + qv[d + 3] * kk.w;
        }
        sc[p] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float res;
    if (fp16acc) {
        // online-softmax factors once per group (the same float ops for every dimension): lane 0 walks the
        // scores and leaves in sc[p] either vs = exp(s - M) (sign clear) or, at a new max, -ms with
        // ms = exp(Mold - M) (sign set, also for ms == 0) where vs = 1; S as in the reference
        if (t == 0) {
            float M = -INFINITY, S = 0.f;
            for (int p = 0; p < n_kv; ++p) {
                const float s = sc[p];
                const float Mold = M;
                float ms = 1.0f, vs = 1.0f;
                if (s > M) {
                    M = s;
                    ms = exp(Mold - M);
                    sc[p] = -ms;
                } else {
                    vs = exp(s - M);
                    sc[p] = vs;
                }
                S = S * ms + vs;
            }
            red[0] = S;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const float S = red[0];
        float acc = 0.f;
        for (int p = 0; p < n_kv; ++p) {
            const float c = sc[p];
            const float vv = vload_half(p * kvs + kvh * 256 + t, vc);
            if (signbit(c)) {
                acc = rnd16(acc * -c);
                acc = rnd16(fma(vv, 1.0f, acc));
            } else {
                acc = rnd16(fma(vv, c, acc));
            }
        }
        const float Sinv = S == 0.0f ? 0.0f : 1.0f / S;
        res = acc * Sinv;
    } else {
        float m = -INFINITY;
        for (int p = t; p < n_kv; p += 256) m = fmax(m, sc[p]);
        red[t] = m;
        for (int st = 128; st > 0; st >>= 1) {
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            if (t < st) red[t] = fmax(red[t], red[t + st]);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const float M = red[0];
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        float ssum = 0.f;
        for (int p = t; p < n_kv; p += 256) { const float e = exp(sc[p] - M); sc[p] = e; ssum += e; }
        red[t] = ssum;
        for (int st = 128; st > 0; st >>= 1) {
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            if (t < st) red[t] += red[t + st];
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const float S = red[0];
        float acc = 0.f;
        for (int p = 0; p < n_kv; ++p) acc += sc[p] * vload_half(p * kvs + kvh * 256 + t, vc);
        res = acc * (1.0f / S);
    }
    const float gt = qf[h * 512 + 256 + t];
    out[h * 256 + t] = res * (1.0f / (1.0f + exp(-gt)));
}

// ---------------------------------------------------------------------------------------------
// Long-context attention (split / flash-decoding), used above BONSAI_ATTN_SPLIT_MIN (512) positions; `attn` above
// stays the exact path (llama.cpp's op order, what the goldens check) for shorter contexts.
// `attn` gives each q head one work-group that walks every position in order, so its cost grows with
// the context and only 24 work-groups run: 2.3 tok/s at 7k positions. Here:
//  - one work-group serves the 6 q heads of one KV head (x NQ query tokens), so each K/V row is read once
//    for all of them;
//  - the positions are cut into splits, one work-group each (online softmax over 128-position tiles inside
//    a split; 8 lanes share each K row so its reads are whole rows; q chunks are bank-padded in local); attn_merge then combines the splits' (max, sum, acc) and applies the output gate.
// Work-group = 256 lanes = the head dim. Group id -> (split, kv head, token group). q is rounded to fp16
// (as llama.cpp's decode path does); scores, softmax and accumulation are fp32. No half-typed variables
// (vload_half/vstore_half only), so it also builds without cl_khr_fp16 (the Mac host harness).
// Requires: the K/V rows of every query token already stored (kv_store runs for the whole batch first).
// ---------------------------------------------------------------------------------------------
//@@ program
#define AS_TP 128       /* positions per tile: lane % 128 = position, lane / 128 = which half of the rows */
#define AS_SCS 129      /* score row stride (padded: lanes walking one row each hit different banks) */
#define AS_G 6          /* q heads per KV head (Ternary-Bonsai-2.5-27B: 24 / 4; host-checked) */
#define AS_SEG 8        /* row max / row sum: 16 segments of 8 positions in parallel, then 16 per row */
#define AS_QSUB 40      /* q kept as 8 chunks of 32 dims, each padded to 40 halves: the 8 lanes that share a
                           K row read 8 chunks of q at once, and this stride puts them in different banks */
#define AS_QROW (8 * AS_QSUB)
#define AS_NSEG (AS_TP / AS_SEG)

inline void attn_split_impl(const int nq, __global const float* qf, int q_stride, __global const half* kc,
                            __global const half* vc, int pos0, int T, int n_head_kv, int split, int nsplit,
                            float scale, __global float* pm, __global float* ps, __global float* pacc,
                            __local half* qs, __local float* sc, __local float* mrow, __local float* srow,
                            __local float* alph, __local float* red)
{
    const int rows = nq * AS_G;
    const int d = get_local_id(0);
    const int gid = get_group_id(0);
    const int si = gid % nsplit, kvh = (gid / nsplit) % n_head_kv, tg = gid / (nsplit * n_head_kv);
    const int n_head = n_head_kv * AS_G, kvs = n_head_kv * 256;
    const int s0 = si * split, s1 = min(s0 + split, pos0 + T);
    // q rows of this group, fp16 in local, in padded 32-dim chunks
    for (int r = 0; r < rows; ++r) {
        const int t = tg * nq + r / AS_G, h = kvh * AS_G + r % AS_G;
        const float x = t < T ? qf[(size_t)t * q_stride + h * 512 + d] : 0.0f;
        vstore_half_rte(x, r * AS_QROW + (d / 32) * AS_QSUB + d % 32, qs);
    }
    if (d < rows) { mrow[d] = -INFINITY; srow[d] = 0.0f; }
    float acc[4 * AS_G];
#pragma unroll
    for (int r = 0; r < 4 * AS_G; ++r) acc[r] = 0.0f;
    for (int j0 = s0; j0 < s1; j0 += AS_TP) {
        barrier(CLK_LOCAL_MEM_FENCE);
        // scores, 32 positions per pass: 8 lanes share a K row (32 dims each, so a wave reads whole rows),
        // each computes its 32-dim partial dot for 6 q rows at a time, then one lane per (row, position) adds 8
        for (int pass = 0; pass < AS_TP / 32; ++pass) {
            const int pj = d / 8, sub = d % 8, p = j0 + pass * 32 + pj;
            float8 k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            if (p < s1) {
                __global const half* kr = kc + (size_t)p * kvs + kvh * 256 + sub * 32;
                k0 = vload_half8(0, kr); k1 = vload_half8(1, kr); k2 = vload_half8(2, kr); k3 = vload_half8(3, kr);
            }
            for (int rg = 0; rg < rows; rg += AS_G) {
#pragma unroll
                for (int i = 0; i < AS_G; ++i) {
                    __local const half* qr = qs + (rg + i) * AS_QROW + sub * AS_QSUB;
                    const float8 q0 = vload_half8(0, qr), q1 = vload_half8(1, qr), q2 = vload_half8(2, qr), q3 = vload_half8(3, qr);
                    const float8 m = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
                    red[(i * 32 + pj) * 9 + sub] = (m.s0 + m.s1 + m.s2 + m.s3) + (m.s4 + m.s5 + m.s6 + m.s7);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (d < AS_G * 32) {
                    const int i = d / 32, j = d % 32, r = rg + i, q = j0 + pass * 32 + j;
                    const int t = tg * nq + r / AS_G;
                    float a = 0.0f;
                    for (int u = 0; u < 8; ++u) a += red[(i * 32 + j) * 9 + u];
                    sc[r * AS_SCS + pass * 32 + j] = (t < T && q < s1 && q <= pos0 + t) ? a * scale : -INFINITY;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = d; e < rows * AS_NSEG; e += 256) {   // segment maxima
            const int r = e / AS_NSEG, g = e % AS_NSEG;
            float m = -INFINITY;
            for (int j = g * AS_SEG; j < g * AS_SEG + AS_SEG; ++j) m = fmax(m, sc[r * AS_SCS + j]);
            red[r * (AS_NSEG + 1) + g] = m;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (d < rows) {   // new running max per row
            const float mo = mrow[d];
            float mt = mo;
            for (int g = 0; g < AS_NSEG; ++g) mt = fmax(mt, red[d * (AS_NSEG + 1) + g]);
            alph[d] = mt == -INFINITY ? 1.0f : (mo == -INFINITY ? 0.0f : exp(mo - mt));
            mrow[d] = mt;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = d; e < rows * AS_NSEG; e += 256) {   // exponentials and segment sums
            const int r = e / AS_NSEG, g = e % AS_NSEG;
            const float m = mrow[r];
            float sum = 0.0f;
            for (int j = g * AS_SEG; j < g * AS_SEG + AS_SEG; ++j) {
                const float s = sc[r * AS_SCS + j];
                const float x = s == -INFINITY ? 0.0f : exp(s - m);
                sc[r * AS_SCS + j] = x; sum += x;
            }
            red[r * (AS_NSEG + 1) + g] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (d < rows) {
            float sum = 0.0f;
            for (int g = 0; g < AS_NSEG; ++g) sum += red[d * (AS_NSEG + 1) + g];
            srow[d] = srow[d] * alph[d] + sum;
        }
#pragma unroll
        for (int r = 0; r < 4 * AS_G; ++r) if (r < rows) acc[r] *= alph[r];
        const int jn = min(AS_TP, s1 - j0);
        for (int j = 0; j < jn; ++j) {
            const float v = vload_half((size_t)(j0 + j) * kvs + kvh * 256 + d, vc);
#pragma unroll
            for (int r = 0; r < 4 * AS_G; ++r) if (r < rows) acc[r] = mad(sc[r * AS_SCS + j], v, acc[r]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int r = 0; r < 4 * AS_G; ++r) {
        if (r >= rows) continue;
        const int t = tg * nq + r / AS_G, h = kvh * AS_G + r % AS_G;
        if (t >= T) continue;
        const size_t b = ((size_t)t * n_head + h) * nsplit + si;
        pacc[b * 256 + d] = acc[r];
        if (d == 0) { pm[b] = mrow[r]; ps[b] = srow[r]; }
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn_split_q1(__global const float* qf, int q_stride, __global const half* kc, __global const half* vc,
                   int pos0, int T, int n_head_kv, int split, int nsplit, float scale,
                   __global float* pm, __global float* ps, __global float* pacc)
{
    __local ushort qs[1 * AS_G * AS_QROW];   // fp16 bits (no half arrays without cl_khr_fp16)
    __local float sc[1 * AS_G * AS_SCS], mrow[1 * AS_G], srow[1 * AS_G], alph[1 * AS_G];
    __local float red[AS_G * 32 * 9 > 1 * AS_G * (AS_NSEG + 1) ? AS_G * 32 * 9 : 1 * AS_G * (AS_NSEG + 1)];
    attn_split_impl(1, qf, q_stride, kc, vc, pos0, T, n_head_kv, split, nsplit, scale, pm, ps, pacc,
                    (__local half*)qs, sc, mrow, srow, alph, red);
}

// Prefill batches (q2 / q4) score with one lane per position against half of the q rows each (q read as a
// local broadcast); decode (q1, above) scores with 8 lanes per K row. Measured on the Galaxy S26+ at 15.9k
// positions: the 8-lane scoring took decode 3.93 -> 5.09 tok/s but prefill 12.5 -> 9.1 tok/s (its extra
// barriers per 6-row group cost more than the reads it saves once a group has 12-24 rows), so each keeps its own.
inline void attn_split_impl_pos(const int nq, __global const float* qf, int q_stride, __global const half* kc,
                            __global const half* vc, int pos0, int T, int n_head_kv, int split, int nsplit,
                            float scale, __global float* pm, __global float* ps, __global float* pacc,
                            __local half* qs, __local float* sc, __local float* mrow, __local float* srow,
                            __local float* alph, __local float* red)
{
    const int rows = nq * AS_G, rpl = (rows + 1) / 2;
    const int d = get_local_id(0);
    const int gid = get_group_id(0);
    const int si = gid % nsplit, kvh = (gid / nsplit) % n_head_kv, tg = gid / (nsplit * n_head_kv);
    const int n_head = n_head_kv * AS_G, kvs = n_head_kv * 256;
    const int s0 = si * split, s1 = min(s0 + split, pos0 + T);
    // q rows of this group, fp16 in local (every lane reads the same q element at a time: a broadcast)
    for (int r = 0; r < rows; ++r) {
        const int t = tg * nq + r / AS_G, h = kvh * AS_G + r % AS_G;
        const float x = t < T ? qf[(size_t)t * q_stride + h * 512 + d] : 0.0f;
        vstore_half_rte(x, r * 256 + d, qs);
    }
    if (d < rows) { mrow[d] = -INFINITY; srow[d] = 0.0f; }
    float acc[4 * AS_G];
#pragma unroll
    for (int r = 0; r < 4 * AS_G; ++r) acc[r] = 0.0f;
    const int jl = d % AS_TP, r0 = (d / AS_TP) * rpl, r1 = min(rows, r0 + rpl);
    for (int j0 = s0; j0 < s1; j0 += AS_TP) {
        barrier(CLK_LOCAL_MEM_FENCE);
        // scores: this lane's position against its half of the rows; the K row is read once for all of them
        {
            const int p = j0 + jl;
            float sa[2 * AS_G];
#pragma unroll
            for (int i = 0; i < 2 * AS_G; ++i) sa[i] = 0.0f;
            if (p < s1) {
                __global const half* kr = kc + (size_t)p * kvs + kvh * 256;
                for (int k = 0; k < 256; k += 8) {
                    const float8 kk = vload_half8(0, kr + k);
#pragma unroll
                    for (int i = 0; i < 2 * AS_G; ++i) {
                        if (i < rpl && r0 + i < r1) {
                            const float8 qq = vload_half8(0, qs + (r0 + i) * 256 + k);
                            sa[i] += dot(qq.lo, kk.lo) + dot(qq.hi, kk.hi);
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2 * AS_G; ++i) {
                const int r = r0 + i;
                if (i < rpl && r < r1) {
                    const int t = tg * nq + r / AS_G;
                    sc[r * AS_SCS + jl] = (t < T && p < s1 && p <= pos0 + t) ? sa[i] * scale : -INFINITY;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = d; e < rows * AS_NSEG; e += 256) {   // segment maxima
            const int r = e / AS_NSEG, g = e % AS_NSEG;
            float m = -INFINITY;
            for (int j = g * AS_SEG; j < g * AS_SEG + AS_SEG; ++j) m = fmax(m, sc[r * AS_SCS + j]);
            red[r * (AS_NSEG + 1) + g] = m;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (d < rows) {   // new running max per row
            const float mo = mrow[d];
            float mt = mo;
            for (int g = 0; g < AS_NSEG; ++g) mt = fmax(mt, red[d * (AS_NSEG + 1) + g]);
            alph[d] = mt == -INFINITY ? 1.0f : (mo == -INFINITY ? 0.0f : exp(mo - mt));
            mrow[d] = mt;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = d; e < rows * AS_NSEG; e += 256) {   // exponentials and segment sums
            const int r = e / AS_NSEG, g = e % AS_NSEG;
            const float m = mrow[r];
            float sum = 0.0f;
            for (int j = g * AS_SEG; j < g * AS_SEG + AS_SEG; ++j) {
                const float s = sc[r * AS_SCS + j];
                const float x = s == -INFINITY ? 0.0f : exp(s - m);
                sc[r * AS_SCS + j] = x; sum += x;
            }
            red[r * (AS_NSEG + 1) + g] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (d < rows) {
            float sum = 0.0f;
            for (int g = 0; g < AS_NSEG; ++g) sum += red[d * (AS_NSEG + 1) + g];
            srow[d] = srow[d] * alph[d] + sum;
        }
#pragma unroll
        for (int r = 0; r < 4 * AS_G; ++r) if (r < rows) acc[r] *= alph[r];
        const int jn = min(AS_TP, s1 - j0);
        for (int j = 0; j < jn; ++j) {
            const float v = vload_half((size_t)(j0 + j) * kvs + kvh * 256 + d, vc);
#pragma unroll
            for (int r = 0; r < 4 * AS_G; ++r) if (r < rows) acc[r] = mad(sc[r * AS_SCS + j], v, acc[r]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int r = 0; r < 4 * AS_G; ++r) {
        if (r >= rows) continue;
        const int t = tg * nq + r / AS_G, h = kvh * AS_G + r % AS_G;
        if (t >= T) continue;
        const size_t b = ((size_t)t * n_head + h) * nsplit + si;
        pacc[b * 256 + d] = acc[r];
        if (d == 0) { pm[b] = mrow[r]; ps[b] = srow[r]; }
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn_split_q2(__global const float* qf, int q_stride, __global const half* kc, __global const half* vc,
                   int pos0, int T, int n_head_kv, int split, int nsplit, float scale,
                   __global float* pm, __global float* ps, __global float* pacc)
{
    __local ushort qs[2 * AS_G * 256];   // fp16 bits (no half arrays without cl_khr_fp16)
    __local float sc[2 * AS_G * AS_SCS], mrow[2 * AS_G], srow[2 * AS_G], alph[2 * AS_G];
    __local float red[2 * AS_G * (AS_NSEG + 1)];
    attn_split_impl_pos(2, qf, q_stride, kc, vc, pos0, T, n_head_kv, split, nsplit, scale, pm, ps, pacc,
                    (__local half*)qs, sc, mrow, srow, alph, red);
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn_split_q4(__global const float* qf, int q_stride, __global const half* kc, __global const half* vc,
                   int pos0, int T, int n_head_kv, int split, int nsplit, float scale,
                   __global float* pm, __global float* ps, __global float* pacc)
{
    __local ushort qs[4 * AS_G * 256];   // fp16 bits (no half arrays without cl_khr_fp16)
    __local float sc[4 * AS_G * AS_SCS], mrow[4 * AS_G], srow[4 * AS_G], alph[4 * AS_G];
    __local float red[4 * AS_G * (AS_NSEG + 1)];
    attn_split_impl_pos(4, qf, q_stride, kc, vc, pos0, T, n_head_kv, split, nsplit, scale, pm, ps, pacc,
                    (__local half*)qs, sc, mrow, srow, alph, red);
}

// combine the splits of one (token, q head): out = sum_i acc_i e^(m_i - M) / sum_i s_i e^(m_i - M), then the
// output gate as in `attn`
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn_merge(__global const float* pm, __global const float* ps, __global const float* pacc, int nsplit,
                int n_head, __global const float* qf, int q_stride, __global float* out)
{
    const int d = get_local_id(0), gid = get_group_id(0);
    const int t = gid / n_head, h = gid % n_head;
    const size_t b = ((size_t)t * n_head + h) * nsplit;
    float M = -INFINITY;
    for (int i = 0; i < nsplit; ++i) M = fmax(M, pm[b + i]);
    float S = 0.0f, acc = 0.0f;
    for (int i = 0; i < nsplit; ++i) {
        const float m = pm[b + i];
        if (m == -INFINITY) continue;
        const float w = exp(m - M);
        S = mad(ps[b + i], w, S);
        acc = mad(pacc[(b + i) * 256 + d], w, acc);
    }
    const float res = S > 0.0f ? acc / S : 0.0f;
    const float gt = qf[(size_t)t * q_stride + h * 512 + 256 + d];
    out[((size_t)t * n_head + h) * 256 + d] = res * (1.0f / (1.0f + exp(-gt)));
}

// ---------------------------------------------------------------------------------------------
// Decode (one query token) split attention, v4: replaces attn_split_q1 for T = 1. Same partials as the
// split kernels (pm / ps / pacc, combined by attn_merge), same math (q rounded to fp16, fp32 scores,
// online softmax, fp32 accumulation), different work layout. Measured on the Galaxy S26+ at 8k positions,
// attn_split_q1 spent 1.55 ms/layer scoring (16 MB of K at ~11 GB/s) and 0.6 ms in its V loop: it scores
// with 8 lanes per K row and adds their partial dots through local memory with two barriers per 32
// positions, and its V loop waits on one 2-byte load per lane per position. Here:
//  - a work-group is one 64-lane wave (no cross-wave barriers) that owns one split of one KV head;
//  - scores: each lane owns AD_TM positions and computes their full 256-dim dots for all 6 q heads in
//    registers (6 x AD_TM accumulators), reading its K rows 8 dims at a time; q comes from local memory
//    (AD_QG 0: every lane reads the same address, a broadcast) or straight from global (AD_QG 1);
//    no partial sums leave the lane, so there are no reductions or barriers in the score loop;
//  - softmax: per tile, 6 row maxima and sums, from the lanes' registers through a 6 x 64 local array;
//  - V: each lane owns 4 dims (64 lanes x 4 = one 512-byte V row per load, coalesced) with 6 float4
//    accumulators, 4 positions per iteration so 4 loads are in flight.
// Local memory is kept small (q 3 KB + p 6 x 4 x AD_TM x 64 B + 1.5 KB) so several work-groups fit per
// compute unit. AD_TM / AD_QG are chosen on the device (BONSAI_ATTN_BENCH builds each variant).
// ---------------------------------------------------------------------------------------------
//@@ program
#ifndef AD_TM
#define AD_TM 2          /* positions per lane per tile: 1, 2 or 4 */
#endif
#ifndef AD_QG
#define AD_QG 0          /* q source in the score loop: 0 local (fp16), 1 global (fp32, rounded to fp16) */
#endif
#define AD_G 6           /* q heads per KV head (host-checked) */
#define AD_WG 64
#define AD_TP (AD_WG * AD_TM)   /* positions per tile */
#define AD_QS 264        /* q row stride in local halfs: rows start 16 bytes apart in the bank cycle */
#define AD_PS 8          /* p row stride per position in local floats (6 used) */

// the AD_TM x 6 score accumulators, by name (a runtime-indexed private array lands in private memory, which
// on Adreno is global memory)
#define AD_ROWS(F) F(0) AD_MORE(F)
#if AD_TM == 1
  #define AD_MORE(F)
#elif AD_TM == 2
  #define AD_MORE(F) F(1)
#elif AD_TM == 4
  #define AD_MORE(F) F(1) F(2) F(3)
#else
  #error AD_TM must be 1, 2 or 4
#endif

#if AD_QG
  #define AD_Q8(h, k) ((float8)(rnd16(qg[(h) * 512 + (k) + 0]), rnd16(qg[(h) * 512 + (k) + 1]), \
                               rnd16(qg[(h) * 512 + (k) + 2]), rnd16(qg[(h) * 512 + (k) + 3]), \
                               rnd16(qg[(h) * 512 + (k) + 4]), rnd16(qg[(h) * 512 + (k) + 5]), \
                               rnd16(qg[(h) * 512 + (k) + 6]), rnd16(qg[(h) * 512 + (k) + 7])))
#else
  #define AD_Q8(h, k) vload_half8(0, qs + (h) * AD_QS + (k))
#endif

inline float ad_dot8(const float8 a, const float8 b, float s)
{
    s = mad(a.s0, b.s0, s); s = mad(a.s1, b.s1, s); s = mad(a.s2, b.s2, s); s = mad(a.s3, b.s3, s);
    s = mad(a.s4, b.s4, s); s = mad(a.s5, b.s5, s); s = mad(a.s6, b.s6, s); s = mad(a.s7, b.s7, s);
    return s;
}

__kernel __attribute__((reqd_work_group_size(AD_WG, 1, 1)))
void attn_dec(__global const float* qf, __global const half* kc, __global const half* vc, int pos0,
              int n_head_kv, int split, int nsplit, float scale,
              __global float* pm, __global float* ps, __global float* pacc)
{
    __local half qs[AD_G * AD_QS];
    __local float pl[AD_TP * AD_PS];          // this tile's probabilities, [position][head]
    __local float red[AD_G * AD_WG];          // per-lane partial max / sum, [head][lane]
    const int l = get_local_id(0);
    const int gid = get_group_id(0);
    const int si = gid % nsplit, kvh = gid / nsplit;
    const int n_head = n_head_kv * AD_G, kvs = n_head_kv * 256;
    const int s0 = si * split, s1 = min(s0 + split, pos0 + 1);
    __global const float* qg = qf + kvh * AD_G * 512;
#if !AD_QG
    for (int e = l; e < AD_G * 256; e += AD_WG) {
        const int h = e / 256, dd = e % 256;
        vstore_half_rte(qg[h * 512 + dd], h * AD_QS + dd, qs);
    }
#endif
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY, m4 = -INFINITY, m5 = -INFINITY;
    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f, z4 = 0.0f, z5 = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;
    __global const half* kb = kc + kvh * 256;
    __global const half* vb = vc + kvh * 256 + 4 * l;
    for (int j0 = s0; j0 < s1; j0 += AD_TP) {
        barrier(CLK_LOCAL_MEM_FENCE);   // q stored (first tile) / the previous tile's p read
        // ---- scores: positions j0 + t*64 + l, full dots in registers
        #define AD_DECL(t) float a##t##0 = 0.0f, a##t##1 = 0.0f, a##t##2 = 0.0f, a##t##3 = 0.0f, a##t##4 = 0.0f, \
            a##t##5 = 0.0f; const int p##t = j0 + (t) * AD_WG + l; \
            __global const half* kr##t = kb + (size_t)min(p##t, s1 - 1) * kvs;
        AD_ROWS(AD_DECL)
#ifndef AD_NO_S
        for (int k = 0; k < 256; k += 8) {
#else
        for (int k = 0; k < 0; k += 8) {
#endif
            #define AD_LOADK(t) const float8 k##t = vload_half8(0, kr##t + k);
            AD_ROWS(AD_LOADK)
            {
                const float8 q = AD_Q8(0, k);
                #define AD_H0(t) a##t##0 = ad_dot8(q, k##t, a##t##0);
                AD_ROWS(AD_H0)
            }
            {
                const float8 q = AD_Q8(1, k);
                #define AD_H1(t) a##t##1 = ad_dot8(q, k##t, a##t##1);
                AD_ROWS(AD_H1)
            }
            {
                const float8 q = AD_Q8(2, k);
                #define AD_H2(t) a##t##2 = ad_dot8(q, k##t, a##t##2);
                AD_ROWS(AD_H2)
            }
            {
                const float8 q = AD_Q8(3, k);
                #define AD_H3(t) a##t##3 = ad_dot8(q, k##t, a##t##3);
                AD_ROWS(AD_H3)
            }
            {
                const float8 q = AD_Q8(4, k);
                #define AD_H4(t) a##t##4 = ad_dot8(q, k##t, a##t##4);
                AD_ROWS(AD_H4)
            }
            {
                const float8 q = AD_Q8(5, k);
                #define AD_H5(t) a##t##5 = ad_dot8(q, k##t, a##t##5);
                AD_ROWS(AD_H5)
            }
        }
        // masked, scaled scores; this lane's tile maxima
        #define AD_MASK(t) { const bool ok = p##t < s1; \
            a##t##0 = ok ? a##t##0 * scale : -INFINITY; a##t##1 = ok ? a##t##1 * scale : -INFINITY; \
            a##t##2 = ok ? a##t##2 * scale : -INFINITY; a##t##3 = ok ? a##t##3 * scale : -INFINITY; \
            a##t##4 = ok ? a##t##4 * scale : -INFINITY; a##t##5 = ok ? a##t##5 * scale : -INFINITY; }
        AD_ROWS(AD_MASK)
        float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY, x4 = -INFINITY, x5 = -INFINITY;
        #define AD_MAX(t) x0 = fmax(x0, a##t##0); x1 = fmax(x1, a##t##1); x2 = fmax(x2, a##t##2); \
            x3 = fmax(x3, a##t##3); x4 = fmax(x4, a##t##4); x5 = fmax(x5, a##t##5);
        AD_ROWS(AD_MAX)
        red[0 * AD_WG + l] = x0; red[1 * AD_WG + l] = x1; red[2 * AD_WG + l] = x2;
        red[3 * AD_WG + l] = x3; red[4 * AD_WG + l] = x4; red[5 * AD_WG + l] = x5;
        barrier(CLK_LOCAL_MEM_FENCE);
        // tile maxima: every lane folds the 64 partials of the 6 heads (local broadcast reads)
        #define AD_FOLDMAX(h, dst) { float v = -INFINITY; for (int i = 0; i < AD_WG; i += 4) { \
            const float4 r = vload4(0, red + (h) * AD_WG + i); v = fmax(v, fmax(fmax(r.x, r.y), fmax(r.z, r.w))); } dst = v; }
        AD_FOLDMAX(0, x0) AD_FOLDMAX(1, x1) AD_FOLDMAX(2, x2) AD_FOLDMAX(3, x3) AD_FOLDMAX(4, x4) AD_FOLDMAX(5, x5)
        // new running maxima and the rescale factors (as attn_split_impl)
        #define AD_NEWMAX(h) const float n##h = fmax(m##h, x##h); \
            const float c##h = n##h == -INFINITY ? 1.0f : (m##h == -INFINITY ? 0.0f : exp(m##h - n##h)); m##h = n##h;
        AD_NEWMAX(0) AD_NEWMAX(1) AD_NEWMAX(2) AD_NEWMAX(3) AD_NEWMAX(4) AD_NEWMAX(5)
        // probabilities into local, and this lane's partial sums
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f, y4 = 0.0f, y5 = 0.0f;
        #define AD_EXP(t) { \
            const float e0 = a##t##0 == -INFINITY ? 0.0f : exp(a##t##0 - m0); \
            const float e1 = a##t##1 == -INFINITY ? 0.0f : exp(a##t##1 - m1); \
            const float e2 = a##t##2 == -INFINITY ? 0.0f : exp(a##t##2 - m2); \
            const float e3 = a##t##3 == -INFINITY ? 0.0f : exp(a##t##3 - m3); \
            const float e4 = a##t##4 == -INFINITY ? 0.0f : exp(a##t##4 - m4); \
            const float e5 = a##t##5 == -INFINITY ? 0.0f : exp(a##t##5 - m5); \
            y0 += e0; y1 += e1; y2 += e2; y3 += e3; y4 += e4; y5 += e5; \
            __local float* pp = pl + ((t) * AD_WG + l) * AD_PS; \
            vstore4((float4)(e0, e1, e2, e3), 0, pp); vstore2((float2)(e4, e5), 0, pp + 4); }
        AD_ROWS(AD_EXP)
        barrier(CLK_LOCAL_MEM_FENCE);   // everyone has read the maxima partials
        red[0 * AD_WG + l] = y0; red[1 * AD_WG + l] = y1; red[2 * AD_WG + l] = y2;
        red[3 * AD_WG + l] = y3; red[4 * AD_WG + l] = y4; red[5 * AD_WG + l] = y5;
        barrier(CLK_LOCAL_MEM_FENCE);
        #define AD_FOLDSUM(h) { float v = 0.0f; for (int i = 0; i < AD_WG; i += 4) { \
            const float4 r = vload4(0, red + (h) * AD_WG + i); v += (r.x + r.y) + (r.z + r.w); } z##h = z##h * c##h + v; }
        AD_FOLDSUM(0) AD_FOLDSUM(1) AD_FOLDSUM(2) AD_FOLDSUM(3) AD_FOLDSUM(4) AD_FOLDSUM(5)
        o0 *= c0; o1 *= c1; o2 *= c2; o3 *= c3; o4 *= c4; o5 *= c5;
        // ---- V: this lane's 4 dims, 4 positions per iteration (rows past s1 have p = 0; their reads are
        // clamped to a stored row)
#ifndef AD_NO_V
        const int jn = min(AD_TP, s1 - j0);
#else
        const int jn = 0;
#endif
        for (int j = 0; j < jn; j += 4) {
            const int r0 = j0 + j, rl = s1 - 1;
            const float4 v0 = vload_half4(0, vb + (size_t)min(r0 + 0, rl) * kvs);
            const float4 v1 = vload_half4(0, vb + (size_t)min(r0 + 1, rl) * kvs);
            const float4 v2 = vload_half4(0, vb + (size_t)min(r0 + 2, rl) * kvs);
            const float4 v3 = vload_half4(0, vb + (size_t)min(r0 + 3, rl) * kvs);
            #define AD_PV(u) { __local const float* pp = pl + (j + (u)) * AD_PS; \
                const float4 pa = vload4(0, pp); const float2 pb = vload2(0, pp + 2 * 2); \
                o0 = mad((float4)pa.x, v##u, o0); o1 = mad((float4)pa.y, v##u, o1); o2 = mad((float4)pa.z, v##u, o2); \
                o3 = mad((float4)pa.w, v##u, o3); o4 = mad((float4)pb.x, v##u, o4); o5 = mad((float4)pb.y, v##u, o5); }
            AD_PV(0) AD_PV(1) AD_PV(2) AD_PV(3)
        }
    }
    // partials of the 6 heads of this split (t = 0), the layout attn_merge reads
    #define AD_OUT(h) { const size_t b = (size_t)(kvh * AD_G + (h)) * nsplit + si; \
        vstore4(o##h, 0, pacc + b * 256 + 4 * l); if (l == 0) { pm[b] = m##h; ps[b] = z##h; } }
    AD_OUT(0) AD_OUT(1) AD_OUT(2) AD_OUT(3) AD_OUT(4) AD_OUT(5)
}

// ---------------------------------------------------------------------------------------------
// Decode split attention, v5 (attn_dec5): the score layout the S26+ hardware probe measured fastest
// (hardware probe on the S26+): the K reads, not the barriers, set the cost.
// Per K row today's attn_split_q1 has 8 lanes read 64 bytes each; here 32 lanes read 16 bytes each, so a
// wave's load instruction covers two whole 512-byte rows. Each lane keeps its 8 dims of the 6 q rows in
// registers (48 floats, rounded to fp16 as llama.cpp's decode path does) and the 32 partial dots of a row
// are added with 5 subgroup shuffles (registers to registers, no local memory, no barrier). Probe at 8k:
// 1.46 ms/layer (today's scoring) -> 0.70 ms.
//  - work-group 256 = 4 waves of 64; one work-group per (split, KV head); tiles of 256 positions;
//  - softmax per tile: one lane per position, wave maxima / sums by shuffles, then the 4 waves via local;
//  - V: 64 lanes x 4 dims read one whole 512-byte row (half4 per lane); the 4 waves take every 4th position,
//    4 rows in flight per lane; the 4 waves' accumulators are added through local memory once per split.
// Every private value is a named scalar / vector (a runtime-indexed private array spills: 58x slower on
// the probe). Needs cl_khr_subgroup_shuffle and a 64-wide subgroup (the S26+ reports 64 for every kernel).
// ---------------------------------------------------------------------------------------------
//@@ program
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#define A5_G 6
#define A5_TP 256                 /* positions per tile = work-group size */
#define A5_PS 8                   /* local floats per position (6 heads used) */

inline float a5_hsum8(const float8 m) { return (m.s0 + m.s1 + m.s2 + m.s3) + (m.s4 + m.s5 + m.s6 + m.s7); }

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn_dec5(__global const float* qf, __global const half* kc, __global const half* vc, int pos0,
               int n_head_kv, int split, int nsplit, float scale,
               __global float* pm, __global float* ps, __global float* pacc, int q_stride, int nrows)
{
    __local float sc[A5_TP * A5_PS];   // the tile's scores, then probabilities [position][head]; at the end the V combine
    __local float red[2 * 4 * A5_G];   // per-wave maxima, per-wave sums
    // nrows > 1 (speculative verify): query row r at position pos0 + r, q at r * q_stride. Each row computes exactly
    // what a one-row launch for that token computes (its own s1; splits past its end stay empty, attn_merge skips
    // them). The rows of one (split, KV head) tile are adjacent groups, so they read the same K/V rows close in time
    // (L2 hits) instead of one row's whole pass after another's.
    const int row = get_group_id(0) % nrows;
    qf += (size_t)row * q_stride; pos0 += row;
    pm += (size_t)row * n_head_kv * A5_G * nsplit; ps += (size_t)row * n_head_kv * A5_G * nsplit;
    pacc += (size_t)row * n_head_kv * A5_G * nsplit * 256;
    const int l = get_local_id(0), gid = get_group_id(0) / nrows;
    const int si = gid % nsplit, kvh = gid / nsplit;
    const int kvs = n_head_kv * 256;
    const int s0 = si * split, s1 = min(s0 + split, pos0 + 1);
    const int c = l % 32, pj = l / 32;          // scores: lane c of 32 on K row pj of 8 per step
    const int w = l / 64, wl = l % 64;          // wave w (softmax, V position stream), lane wl in it
    __global const float* qh = qf + kvh * A5_G * 512 + c * 8;
    const float8 q0 = convert_float8(convert_half8_rte(vload8(0, qh)));
    const float8 q1 = convert_float8(convert_half8_rte(vload8(0, qh + 512)));
    const float8 q2 = convert_float8(convert_half8_rte(vload8(0, qh + 1024)));
    const float8 q3 = convert_float8(convert_half8_rte(vload8(0, qh + 1536)));
    const float8 q4 = convert_float8(convert_half8_rte(vload8(0, qh + 2048)));
    const float8 q5 = convert_float8(convert_half8_rte(vload8(0, qh + 2560)));
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY, m4 = -INFINITY, m5 = -INFINITY;
    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f, z4 = 0.0f, z5 = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;
    __global const half* kb = kc + kvh * 256 + c * 8;
    __global const half* vb = vc + kvh * 256 + wl * 4;
    for (int j0 = s0; j0 < s1; j0 += A5_TP) {
        const int jn = min(A5_TP, s1 - j0);
        barrier(CLK_LOCAL_MEM_FENCE);   // the previous tile's probabilities have been read
        // ---- scores (every lane runs the same trip count: the shuffles need the whole wave)
#ifndef A5_NO_S
        for (int it = 0; it < jn; it += 8) {
#else
        for (int it = 0; it < 0; it += 8) {
#endif
            const int jj = it + pj;
            const float8 k = vload_half8(0, kb + (size_t)min(j0 + jj, s1 - 1) * kvs);
            float a0 = a5_hsum8(q0 * k), a1 = a5_hsum8(q1 * k), a2 = a5_hsum8(q2 * k);
            float a3 = a5_hsum8(q3 * k), a4 = a5_hsum8(q4 * k), a5 = a5_hsum8(q5 * k);
            for (uint x = 16; x > 0; x >>= 1) {
                a0 += sub_group_shuffle_xor(a0, x); a1 += sub_group_shuffle_xor(a1, x); a2 += sub_group_shuffle_xor(a2, x);
                a3 += sub_group_shuffle_xor(a3, x); a4 += sub_group_shuffle_xor(a4, x); a5 += sub_group_shuffle_xor(a5, x);
            }
            if (c == 0 && jj < jn) {
                __local float* r = sc + jj * A5_PS;
                vstore4((float4)(a0, a1, a2, a3) * scale, 0, r); vstore2((float2)(a4, a5) * scale, 0, r + 4);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- softmax over the tile: lane l = position j0 + l
        float e0 = -INFINITY, e1 = -INFINITY, e2 = -INFINITY, e3 = -INFINITY, e4 = -INFINITY, e5 = -INFINITY;
        if (l < jn) {
            const float4 ea = vload4(0, sc + l * A5_PS); const float2 eb = vload2(0, sc + l * A5_PS + 4);
            e0 = ea.x; e1 = ea.y; e2 = ea.z; e3 = ea.w; e4 = eb.x; e5 = eb.y;
        }
        float x0 = e0, x1 = e1, x2 = e2, x3 = e3, x4 = e4, x5 = e5;
        for (uint x = 32; x > 0; x >>= 1) {
            x0 = fmax(x0, sub_group_shuffle_xor(x0, x)); x1 = fmax(x1, sub_group_shuffle_xor(x1, x));
            x2 = fmax(x2, sub_group_shuffle_xor(x2, x)); x3 = fmax(x3, sub_group_shuffle_xor(x3, x));
            x4 = fmax(x4, sub_group_shuffle_xor(x4, x)); x5 = fmax(x5, sub_group_shuffle_xor(x5, x));
        }
        if (wl == 0) {
            red[w * A5_G + 0] = x0; red[w * A5_G + 1] = x1; red[w * A5_G + 2] = x2;
            red[w * A5_G + 3] = x3; red[w * A5_G + 4] = x4; red[w * A5_G + 5] = x5;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #define A5_NEWMAX(h) { const float t = fmax(fmax(red[h], red[A5_G + h]), fmax(red[2 * A5_G + h], red[3 * A5_G + h])); \
            const float n = fmax(m##h, t); \
            const float cf = n == -INFINITY ? 1.0f : (m##h == -INFINITY ? 0.0f : exp(m##h - n)); \
            m##h = n; z##h *= cf; o##h *= cf; }
        A5_NEWMAX(0) A5_NEWMAX(1) A5_NEWMAX(2) A5_NEWMAX(3) A5_NEWMAX(4) A5_NEWMAX(5)
        e0 = e0 == -INFINITY ? 0.0f : exp(e0 - m0); e1 = e1 == -INFINITY ? 0.0f : exp(e1 - m1);
        e2 = e2 == -INFINITY ? 0.0f : exp(e2 - m2); e3 = e3 == -INFINITY ? 0.0f : exp(e3 - m3);
        e4 = e4 == -INFINITY ? 0.0f : exp(e4 - m4); e5 = e5 == -INFINITY ? 0.0f : exp(e5 - m5);
        vstore4((float4)(e0, e1, e2, e3), 0, sc + l * A5_PS); vstore2((float2)(e4, e5), 0, sc + l * A5_PS + 4);
        for (uint x = 32; x > 0; x >>= 1) {
            e0 += sub_group_shuffle_xor(e0, x); e1 += sub_group_shuffle_xor(e1, x); e2 += sub_group_shuffle_xor(e2, x);
            e3 += sub_group_shuffle_xor(e3, x); e4 += sub_group_shuffle_xor(e4, x); e5 += sub_group_shuffle_xor(e5, x);
        }
        if (wl == 0) {
            __local float* r = red + 4 * A5_G + w * A5_G;
            r[0] = e0; r[1] = e1; r[2] = e2; r[3] = e3; r[4] = e4; r[5] = e5;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #define A5_SUM(h) z##h += (red[4 * A5_G + h] + red[5 * A5_G + h]) + (red[6 * A5_G + h] + red[7 * A5_G + h]);
        A5_SUM(0) A5_SUM(1) A5_SUM(2) A5_SUM(3) A5_SUM(4) A5_SUM(5)
        // ---- V: wave w takes positions w, w+4, ...; 4 rows in flight (j + 12 <= 255 always)
#ifndef A5_NO_V
        for (int j = w; j < jn; j += 16) {
#else
        for (int j = w; j < 0; j += 16) {
#endif
            const int rl = s1 - 1;
            const float4 v0 = vload_half4(0, vb + (size_t)min(j0 + j, rl) * kvs);
            const float4 v1 = vload_half4(0, vb + (size_t)min(j0 + j + 4, rl) * kvs);
            const float4 v2 = vload_half4(0, vb + (size_t)min(j0 + j + 8, rl) * kvs);
            const float4 v3 = vload_half4(0, vb + (size_t)min(j0 + j + 12, rl) * kvs);
            #define A5_PV(u) { __local const float* pp = sc + (j + 4 * (u)) * A5_PS; \
                const float4 pa = vload4(0, pp); const float2 pb = vload2(0, pp + 4); \
                o0 = mad((float4)pa.x, v##u, o0); o1 = mad((float4)pa.y, v##u, o1); o2 = mad((float4)pa.z, v##u, o2); \
                o3 = mad((float4)pa.w, v##u, o3); o4 = mad((float4)pb.x, v##u, o4); o5 = mad((float4)pb.y, v##u, o5); }
            A5_PV(0) A5_PV(1) A5_PV(2) A5_PV(3)
        }
    }
    // ---- add waves 1..3's accumulators into wave 0 through local memory (64 lanes x 24 floats = 6 KB)
    for (int r = 1; r < 4; ++r) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (w == r) {
            __local float* t = sc + wl * 24;
            vstore4(o0, 0, t); vstore4(o1, 1, t); vstore4(o2, 2, t); vstore4(o3, 3, t); vstore4(o4, 4, t); vstore4(o5, 5, t);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (w == 0) {
            __local const float* t = sc + wl * 24;
            o0 += vload4(0, t); o1 += vload4(1, t); o2 += vload4(2, t); o3 += vload4(3, t); o4 += vload4(4, t); o5 += vload4(5, t);
        }
    }
    if (w == 0) {
        #define A5_OUT(h) { const size_t b = (size_t)(kvh * A5_G + (h)) * nsplit + si; \
            vstore4(o##h, 0, pacc + b * 256 + wl * 4); if (wl == 0) { pm[b] = m##h; ps[b] = z##h; } }
        A5_OUT(0) A5_OUT(1) A5_OUT(2) A5_OUT(3) A5_OUT(4) A5_OUT(5)
    }
}

// FFN (ggml_swiglu, LLM_FFN_SILU + LLM_FFN_PAR): y = silu(gate) * up
//@@ program
__kernel void swiglu(__global const float* g, __global const float* u, __global float* y, int n)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    const float x = g[i];
    y[i] = (x / (1.0f + exp(-x))) * u[i];
}

//@@ program @@nt 2 3 4
// tq_gemv for NT tokens (speculative verify: the last token plus its drafts): the digits of each block are
// decoded once and dotted with every token's activations.  Same integer sums and per-block float
// expression as tq_gemv (tq_block), so each token's result is that of a separate tq_gemv.
// part[(gy*NT + t)*N + r]
#define CATN_(a, b) a##b
#define CATN(a, b) CATN_(a, b)
#define DIG_STEP(pl, te, to) { const uint ue_ = (te) * 3u, uo_ = (to) * 3u; \
    pl = ((ue_ >> 8) & 0x00030003u) | (uo_ & 0x03000300u); te = ue_ & 0x00FF00FFu; to = uo_ & 0x00FF00FFu; }
inline int dot8n(uint8 D, uint8 A)
{
    return dot4(D.s0, A.s0) + dot4(D.s1, A.s1) + dot4(D.s2, A.s2) + dot4(D.s3, A.s3)
         + dot4(D.s4, A.s4) + dot4(D.s5, A.s5) + dot4(D.s6, A.s6) + dot4(D.s7, A.s7);
}
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void CATN(tq_gemvn, NT)(__global const uint* W, uint w_off, __global const uint* W2, uint w2_off, int N1, int N, int sps,
                        int s_total, int K, __global const uint* q, __global const float* qd, __global const int* qsum,
                        __global float* part)
{
    __local uint la[NT * 64];
    // per token and block pair kb: (qd[2kb], qsum[2kb], qd[2kb+1], qsum[2kb+1]) in one float4 (one local load)
    __local float4 lq[NT * 4];
    const int r = get_global_id(0), lid = get_local_id(0);
    const int gy = get_group_id(1);
    const int s_beg = gy * sps, s_end = min(s_beg + sps, s_total);
    const int KU = K >> 2, KB = K >> 5;
    const int sec = r >= N1, Nm = sec ? N - N1 : N1, rr = sec ? r - N1 : r;
    __global const uint* Wb = sec ? W2 + w2_off : W + w_off;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    for (int s = s_beg; s < s_end; ++s) {
        __global const uint* p = Wb + (uint)(s * 14) * (uint)Nm;
        uint w[14];
        LOAD_SB(w, p, Nm, rr)
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int t = 0; t < NT; ++t) la[t * 64 + lid] = q[t * KU + s * 64 + lid];
        if (lid < NT * 8) {
            __local float* lqf = (__local float*)lq + ((lid >> 3) << 4) + ((lid & 6) << 1) + ((lid & 1) << 1);
            const int qx = (lid >> 3) * KB + s * 8 + (lid & 7);
            lqf[0] = qd[qx]; lqf[1] = as_float(qsum[qx]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float2 dp = convert_float2(as_half2(w[13]));
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint te0 = w[3 * kb] & 0x00FF00FFu, to0 = (w[3 * kb] >> 8) & 0x00FF00FFu;
            uint te1 = w[3 * kb + 1] & 0x00FF00FFu, to1 = (w[3 * kb + 1] >> 8) & 0x00FF00FFu;
            uint te2 = w[3 * kb + 2] & 0x00FF00FFu, to2 = (w[3 * kb + 2] >> 8) & 0x00FF00FFu;
            uint8 D0, D1;
            DIG_STEP(D0.s0, te0, to0) DIG_STEP(D0.s1, te0, to0) DIG_STEP(D0.s2, te0, to0) DIG_STEP(D0.s3, te0, to0)
            DIG_STEP(D0.s4, te0, to0) DIG_STEP(D0.s5, te1, to1) DIG_STEP(D0.s6, te1, to1) DIG_STEP(D0.s7, te1, to1)
            DIG_STEP(D1.s0, te1, to1) DIG_STEP(D1.s1, te1, to1) DIG_STEP(D1.s2, te2, to2) DIG_STEP(D1.s3, te2, to2)
            DIG_STEP(D1.s4, te2, to2) DIG_STEP(D1.s5, te2, to2) DIG_STEP(D1.s6, te2, to2)
            const uint tl = (w[12] >> (8 * kb)) & 255u;
            const uint tte = tl | ((tl * 9u) << 16), tto = (tl * 3u) | ((tl * 27u) << 16);
            D1.s7 = (((((tte & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u))
                  | (((((tto & 0x00FF00FFu) * 3u) >> 8) & 0x00030003u) << 8);
            const float dw = kb < 2 ? dp.x : dp.y;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                __local const uint* a = la + t * 64 + kb * 16;
                const int s0 = dot8n(D0, vload8(0, a)), s1 = dot8n(D1, vload8(1, a));
                const float4 Q = lq[t * 4 + kb];
                acc[t] += dw * (Q.x * (float)(s0 - as_int(Q.y)) + Q.z * (float)(s1 - as_int(Q.w)));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) part[(gy * NT + t) * N + r] = acc[t];
}

//@@ program @@nt 1 2 3 4 8
// Q4_0 GEMV for the MTP draft layer (ggml Q4_0: weight = d * (nibble - 8), 32 per block; fp32 activations,
// the draft only needs to be close: its tokens are verified by the main model).  convert.py pack_q4_0 layout:
// nibble plane uint4 [(s*8 + b)*N + r] for 256-weight group s, block b; scale plane 8 x fp16 [s*N + r].
// NT token rows of x (stride K); split-K partials part[(gy*NT + t)*N + r] (tq_reduce adds them).
#define CATQ_(a, b) a##b
#define CATQ(a, b) CATQ_(a, b)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void CATQ(q4_gemv, NT)(__global const uint* W, uint w_off, int N, int sps, int s_total, int K,
                       __global const float* x, __global float* part)
{
    __local float lx[NT * 256];
    const int r = get_global_id(0), lid = get_local_id(0);
    const int gy = get_group_id(1);
    const int s_beg = gy * sps, s_end = min(s_beg + sps, s_total);
    __global const uint* Wq = W + w_off;
    __global const uint* Wd = W + w_off + (uint)N * (uint)(K >> 3);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    for (int s = s_beg; s < s_end; ++s) {
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int t = 0; t < NT; ++t) vstore4(vload4(0, x + t * K + s * 256 + lid * 4), 0, lx + t * 256 + lid * 4);
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint4 dv = vload4((uint)s * (uint)N + (uint)r, Wd);
        const uint du[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint4 nb = vload4((uint)(s * 8 + b) * (uint)N + (uint)r, Wq);
            const float d = (b & 1) ? convert_float(as_half2(du[b >> 1]).y) : convert_float(as_half2(du[b >> 1]).x);
            const uint nu[4] = {nb.x, nb.y, nb.z, nb.w};
            float lo[16], hi[16];
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    lo[4 * u + c] = (float)((int)((nu[u] >> (8 * c)) & 15u) - 8);
                    hi[4 * u + c] = (float)((int)((nu[u] >> (8 * c + 4)) & 15u) - 8);
                }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                __local const float* a = lx + t * 256 + b * 32;
                float sm = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) sm += lo[j] * a[j] + hi[j] * a[16 + j];
                acc[t] += d * sm;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) part[(gy * NT + t) * N + r] = acc[t];
}

//@@ program @@nt 1 2 3 4 8
// Q4_0 GEMV for the draft layer on int8 activations (q8_quant below): per 32-block, with nibble n and q8 q,
// sum d * (n - 8) * dq * q = d * dq * (S - 8 * qsum), S = sum n * q by the integer dot.  Drafts are verified by the
// main model, so their precision only moves the acceptance rate, never the output.  Layout as q4_gemv.
#define CATR_(a, b) a##b
#define CATR(a, b) CATR_(a, b)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void CATR(q4q_gemv, NT)(__global const uint* W, uint w_off, int N, int sps, int s_total, int K,
                        __global const uint* q, __global const float* qd, __global const int* qsum, __global float* part)
{
    __local uint la[NT * 64];
    __local float lqd[NT * 8];
    __local int lqs[NT * 8];
    const int r = get_global_id(0), lid = get_local_id(0);
    const int gy = get_group_id(1);
    const int s_beg = gy * sps, s_end = min(s_beg + sps, s_total);
    const int KU = K >> 2, KB = K >> 5;
    __global const uint* Wq = W + w_off;
    __global const uint* Wd = W + w_off + (uint)N * (uint)(K >> 3);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    for (int s = s_beg; s < s_end; ++s) {
        const uint4 dv = vload4((uint)s * (uint)N + (uint)r, Wd);
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int t = 0; t < NT; ++t) la[t * 64 + lid] = q[t * KU + s * 64 + lid];
        if (lid < NT * 8) { lqd[lid] = qd[(lid >> 3) * KB + s * 8 + (lid & 7)]; lqs[lid] = qsum[(lid >> 3) * KB + s * 8 + (lid & 7)]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float2 d01 = convert_float2(as_half2(dv.x)), d23 = convert_float2(as_half2(dv.y));
        const float2 d45 = convert_float2(as_half2(dv.z)), d67 = convert_float2(as_half2(dv.w));
        const float dws[8] = {d01.x, d01.y, d23.x, d23.y, d45.x, d45.y, d67.x, d67.y};
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint4 nb = vload4((uint)(s * 8 + b) * (uint)N + (uint)r, Wq);
            const uint4 lo = nb & (uint4)0x0F0F0F0Fu, hi = (nb >> 4) & (uint4)0x0F0F0F0Fu;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint8 A = vload8(0, la + t * 64 + b * 8);
                const int S = dot4(lo.x, A.s0) + dot4(lo.y, A.s1) + dot4(lo.z, A.s2) + dot4(lo.w, A.s3)
                            + dot4(hi.x, A.s4) + dot4(hi.y, A.s5) + dot4(hi.z, A.s6) + dot4(hi.w, A.s7);
                acc[t] += dws[b] * (lqd[t * 8 + b] * (float)(S - 8 * lqs[t * 8 + b]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) part[(gy * NT + t) * N + r] = acc[t];
}

//@@ program
// Q8_0 quantization of n fp32 values (rows of the draft layer's input): one work-item per 32-block,
// d = amax / 127, q = rint(x / d); q packed 4 per uint at q[i * 8..], scale qd[i], sum qsum[i]
__kernel void q8_quant(__global const float* x, int nb, __global uint* q, __global float* qd, __global int* qsum)
{
    const int i = get_global_id(0);
    if (i >= nb) return;
    __global const float* xb = x + i * 32;
    float amax = 0.f;
    for (int j = 0; j < 32; j += 4) {
        const float4 v = vload4(0, xb + j);
        amax = fmax(amax, fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w))));
    }
    const float d = amax / 127.0f, id = amax > 0.f ? 127.0f / amax : 0.f;
    int sum = 0;
    for (int j = 0; j < 8; ++j) {
        const int4 c = convert_int4_rte(vload4(0, xb + 4 * j) * id);
        sum += c.x + c.y + c.z + c.w;
        q[i * 8 + j] = (uint)(c.x & 255) | ((uint)(c.y & 255) << 8) | ((uint)(c.z & 255) << 16) | ((uint)(c.w & 255) << 24);
    }
    qd[i] = d;
    qsum[i] = sum;
}

//@@ program
// MTP input: concat(rms_norm(emb) * enorm, rms_norm(h) * hnorm) (qwen35.cpp graph_mtp mtp_enorm / mtp_hnorm /
// mtp_concat) for one token row: one group of 256, out[0..n) = e part, out[n..2n) = h part.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void mtp_concat(__global const float* e, int e_off, __global const float* h, int h_off, __global const float* we,
                uint we_off, __global const float* wh, uint wh_off, float eps, int n, __global float* out, int o_off)
{
    __local float red[256];
    const int t = get_local_id(0);
    e += e_off; h += h_off; out += o_off;
    for (int pass = 0; pass < 2; ++pass) {
        __global const float* x = pass ? h : e;
        float s = 0.f;
        for (int i = t; i < n; i += 256) s += x[i] * x[i];
        red[t] = s;
        for (int st = 128; st > 0; st >>= 1) {
            barrier(CLK_LOCAL_MEM_FENCE);
            if (t < st) red[t] += red[t + st];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float sc = 1.0f / sqrt(red[0] / n + eps);
        barrier(CLK_LOCAL_MEM_FENCE);
        __global const float* w = pass ? wh + wh_off : we + we_off;
        for (int i = t; i < n; i += 256) out[pass * n + i] = x[i] * sc * w[i];
    }
}
