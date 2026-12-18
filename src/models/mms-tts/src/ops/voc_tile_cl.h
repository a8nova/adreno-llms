#pragma once
// Kernels for the bounded-memory vocoder convolutions (see conv1d_tiled and
// convt1d_tiled in vocoder.cpp). Kept in the binary on purpose: the app copies
// kernels/ only on first install, so a new or changed .cl file would be missing
// on phones that upgrade.
static const char* const kVocTileCl = R"CLC(
#ifdef USE_FP16
  #pragma OPENCL EXTENSION cl_khr_fp16 : enable
  typedef half storage_t;
  #define LOAD(p,i)     vload_half((i),(p))
  #define STORE(p,i,v)  vstore_half((v),(i),(p))
  #define LOAD4(p,i)    vload_half4(0,(p)+(i))
  #define STORE4(p,i,v) vstore_half4((v),0,(p)+(i))
#else
  typedef float storage_t;
  #define LOAD(p,i)     ((p)[(i)])
  #define STORE(p,i,v)  ((p)[(i)] = (v))
  #define LOAD4(p,i)    vload4(0,(p)+(i))
  #define STORE4(p,i,v) vstore4((v),0,(p)+(i))
#endif

// out[oc, t] = bias[oc] (+ resid[oc, t]); GEMM then accumulates on top (beta = 1).
__kernel void voc_fill_bias_resid(
    __global       storage_t* out,
    __global const storage_t* bias,
    __global const storage_t* resid,
    const int C_out, const int L_out, const int has_bias, const int has_resid) {
    const int col = get_global_id(0) * 4;
    const int oc  = get_global_id(1);
    if (oc >= C_out || col >= L_out) return;
    const int base = oc * L_out + col;
    const float b = has_bias ? (float)LOAD(bias, oc) : 0.0f;
    const int n = min(4, L_out - col);
    if (n == 4) {
        float4 v = (float4)(b);
        if (has_resid) v += LOAD4(resid, base);
        STORE4(out, base, v);
        return;
    }
    for (int i = 0; i < n; ++i) {
        float v = b;
        if (has_resid) v += (float)LOAD(resid, base + i);
        STORE(out, base + i, v);
    }
}

// Columns [col0, col0 + n_col) of the im2col matrix, stored densely as
// [C_in * K, n_col]. Optional leaky_relu(0.1) on the input.
__kernel void voc_im2col_tile(
    __global const storage_t* in,        // [C_in, L_in]
    __global       storage_t* out,       // [C_in * K, n_col]
    const int C_in, const int L_in, const int col0, const int n_col,
    const int K, const int stride, const int padding, const int dilation,
    const int leaky_in) {
    const int c   = get_global_id(0) * 4;
    const int k   = get_global_id(1);
    const int ic  = get_global_id(2);
    if (c >= n_col || k >= K || ic >= C_in) return;
    const int base_out = (ic * K + k) * n_col + c;
    const int in_base  = ic * L_in;
    const int src0     = (col0 + c) * stride + k * dilation - padding;
    const int n        = min(4, n_col - c);
    if (stride == 1 && n == 4 && src0 >= 0 && src0 + 3 < L_in) {
        float4 v = LOAD4(in, in_base + src0);
        if (leaky_in) v = fmax(v, (float4)0.0f) + fmin(v, (float4)0.0f) * 0.1f;
        STORE4(out, base_out, v);
        return;
    }
    for (int i = 0; i < n; ++i) {
        const int src = src0 + i * stride;
        float v = 0.0f;
        if (src >= 0 && src < L_in) {
            v = (float)LOAD(in, in_base + src);
            if (leaky_in) v = fmax(v, 0.0f) + fmin(v, 0.0f) * 0.1f;
        }
        STORE(out, base_out + i, v);
    }
}

// Overlap-add for ConvTranspose1d. y = W^T x holds, for every input frame, the
// K output samples that frame contributes: y[(oc*K + k), t_in - tin0]. Output
// sample t gets every (k, t_in) with t_in*stride + k - padding == t.
__kernel void voc_overlap_add(
    __global const storage_t* y,         // [C_out * K, n_in]
    __global       storage_t* out,       // [C_out, L_out]
    __global const storage_t* bias,      // [C_out]
    const int C_out, const int L_out, const int L_in, const int K,
    const int stride, const int padding, const int t0, const int n_t,
    const int tin0, const int n_in, const int has_bias) {
    const int dt = get_global_id(0);
    const int oc = get_global_id(1);
    if (dt >= n_t || oc >= C_out) return;
    const int pos = t0 + dt + padding;
    int t_in = pos / stride;
    float v = has_bias ? (float)LOAD(bias, oc) : 0.0f;
    for (int k = pos - t_in * stride; k < K; k += stride, --t_in) {
        if (t_in < 0) break;
        if (t_in < L_in) v += (float)LOAD(y, (oc * K + k) * n_in + (t_in - tin0));
    }
    STORE(out, oc * L_out + t0 + dt, v);
}
)CLC";
