// Everything around the matrix products: fbank, subsampling convs, attention, conv modules, norms, beam step.
// fp32 throughout. Only log_softmax_topk uses local memory (8 bytes x WG); every other kernel runs with any
// work-group size. T = time steps, C = channels (always a multiple of 4), buffers are [T, C] row-major.

inline float4 swoosh_r4(float4 x) {
  const float4 z = x - 1.0f;
  return fmax(z, (float4)(0.0f)) + log(1.0f + exp(-fabs(z))) - 0.08f * x - 0.313261687f;
}

// ---------------------------------------------------------------- fbank (lhotse Fbank, snip_edges=False)
// One 10 ms frame per work-item: 400 reflect-padded samples, DC removed, pre-emphasis 0.97, povey window.
__kernel void fb_frame(__global const float* restrict wav, int N, __global const float* restrict win,
                       __global float* restrict O) {
  const int f = get_global_id(0);
  const int p0 = f * 160 - 120;  // 120 = (400 - 160) / 2 on the left
  float s = 0.0f;
  for (int i = 0; i < 400; i++) {
    int p = p0 + i;
    p = p < 0 ? -1 - p : (p >= N ? 2 * N - 1 - p : p);
    s += wav[clamp(p, 0, N - 1)];
  }
  const float mean = s / 400.0f;
  __global float* o = O + f * 400;
  float prev = 0.0f;
  for (int i = 0; i < 400; i++) {
    int p = p0 + i;
    p = p < 0 ? -1 - p : (p >= N ? 2 * N - 1 - p : p);
    const float v = wav[clamp(p, 0, N - 1)] - mean;
    o[i] = (i == 0 ? v * 0.03f : v - 0.97f * prev) * win[i];
    prev = v;
  }
}

// 512-point FFT of each frame in three radix-8 Stockham passes, S = 1, 8, 64; 64 work-items per frame and pass.
// tw[k] = exp(-2 pi i k / 512). The first pass reads the 400 real samples, zero-padded.
inline float2 cmul(float2 a, float2 b) { return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
inline float2 mul_mi(float2 a) { return (float2)(a.y, -a.x); }  // a * -i
#define FFT8_BODY(LOAD)                                                                                    \
  const int i = get_global_id(0), f = get_global_id(1), k = i & (S - 1);                                   \
  float2 v0 = LOAD(0), v1 = LOAD(1), v2 = LOAD(2), v3 = LOAD(3), v4 = LOAD(4), v5 = LOAD(5), v6 = LOAD(6), v7 = LOAD(7); \
  if (S > 1) {                                                                                             \
    const int m = k * (64 / S);                                                                            \
    v1 = cmul(v1, tw[m]); v2 = cmul(v2, tw[2 * m]); v3 = cmul(v3, tw[3 * m]); v4 = cmul(v4, tw[4 * m]);    \
    v5 = cmul(v5, tw[5 * m]); v6 = cmul(v6, tw[6 * m]); v7 = cmul(v7, tw[7 * m]);                          \
  }                                                                                                        \
  const float2 a0 = v0 + v4, a1 = v0 - v4, a2 = v2 + v6, a3 = mul_mi(v2 - v6);                             \
  const float2 b0 = v1 + v5, b1 = v1 - v5, b2 = v3 + v7, b3 = mul_mi(v3 - v7);                             \
  const float2 e0 = a0 + a2, e2 = a0 - a2, e1 = a1 + a3, e3 = a1 - a3;                                     \
  const float2 o0 = b0 + b2, o2 = mul_mi(b0 - b2), p1 = b1 + b3, p3 = b1 - b3;                             \
  const float2 o1 = (float2)(p1.x + p1.y, p1.y - p1.x) * 0.70710678118654752f;                             \
  const float2 o3 = (float2)(p3.y - p3.x, -p3.x - p3.y) * 0.70710678118654752f;                            \
  __global float2* o = O + f * 512 + (i - k) * 8 + k;                                                      \
  o[0] = e0 + o0; o[S] = e1 + o1; o[2 * S] = e2 + o2; o[3 * S] = e3 + o3;                                  \
  o[4 * S] = e0 - o0; o[5 * S] = e1 - o1; o[6 * S] = e2 - o2; o[7 * S] = e3 - o3;
#define LOAD_REAL(n) (float2)(i + n * 64 < 400 ? X[f * 400 + i + n * 64] : 0.0f, 0.0f)
#define LOAD_CPLX(n) X[f * 512 + i + n * 64]
__kernel void fft_first(__global const float* restrict X, __global const float2* restrict tw, __global float2* restrict O) {
  const int S = 1;
  FFT8_BODY(LOAD_REAL)
}
__kernel void fft_pass(__global const float2* restrict X, __global const float2* restrict tw, __global float2* restrict O, int S) {
  FFT8_BODY(LOAD_CPLX)
}

// |FFT|^2 into 80 mel banks over their nonzero bins [rng[2b], rng[2b + 1]), log(max(e, eps))
__kernel void fb_mel(__global const float2* restrict F, __global const float* restrict mel,
                     __global const int* restrict rng, __global float* restrict O) {
  const int b = get_global_id(0), f = get_global_id(1);
  float e = 0.0f;
  for (int i = rng[2 * b]; i < rng[2 * b + 1]; i++) {
    const float2 v = F[f * 512 + i];
    e += mel[b * 256 + i] * (v.x * v.x + v.y * v.y);
  }
  O[f * 80 + b] = log(fmax(e, 1.1920928955078125e-07f));
}

// ---------------------------------------------------------------- subsampling.py
// First 3x3 conv (1 -> 8 channels, frequency padded by 1) + SwooshR, X [H, Wd], Y [H - 2, Wd, 8], W packed [2][9][4]
__kernel void conv_first(__global const float* restrict X, int Wd, __global const float* restrict W,
                         __global const float* restrict B, __global float* restrict Y) {
  const int cg = get_global_id(0), ox = get_global_id(1), oy = get_global_id(2);
  __global const float* w = W + cg * 36;
  float4 acc = vload4(cg, B);
  for (int ky = 0; ky < 3; ky++)
    for (int kx = 0; kx < 3; kx++) {
      const int x = ox - 1 + kx;
      if (x >= 0 && x < Wd) acc += X[(oy + ky) * Wd + x] * vload4(ky * 3 + kx, w);
    }
  vstore4(swoosh_r4(acc), 0, Y + (oy * Wd + ox) * 8 + cg * 4);
}

// The other 3x3 convs are matrix products of their patches: X [H, Wd, C] -> O [Hout * Wout, 9 C], no padding
__kernel void patches(__global const float* restrict X, int C, int Wd, int Wout, int SH, int SW, __global float* restrict O) {
  const int i = get_global_id(0), ky = get_global_id(1), p = get_global_id(2);
  const int oy = p / Wout, ox = p % Wout;
  vstore4(vload4(i, X + ((oy * SH + ky) * Wd + ox * SW) * C), i, O + (p * 3 + ky) * 3 * C);
}

// ConvNeXt's depthwise 7x7 on [H, Wd, C], 4 channels per work-item, W transposed to [49][C]
__kernel void dwconv7x7(__global const float* restrict X, int C, int H, int Wd, __global const float* restrict W,
                        __global const float* restrict B, __global float* restrict Y) {
  const int c = get_global_id(0) * 4, ox = get_global_id(1), oy = get_global_id(2);
  float4 acc = vload4(0, B + c);
  const int kx0 = max(0, 3 - ox), kx1 = min(7, Wd + 3 - ox);
  for (int ky = max(0, 3 - oy); ky < min(7, H + 3 - oy); ky++) {
    __global const float* in = X + (oy + ky - 3) * Wd * C + (ox - 3) * C + c;
    __global const float* w = W + ky * 7 * C + c;
    for (int kx = kx0; kx < kx1; kx++) acc += vload4(0, w + kx * C) * vload4(0, in + kx * C);
  }
  vstore4(acc, 0, Y + (oy * Wd + ox) * C + c);
}

// ConvNeXt output X + its bypass Z, both [T, F, C] -> [T, C * F], what encoder_embed.out reads
__kernel void embed_reshape(__global const float* restrict X, __global const float* restrict Z, int C, int F,
                            __global float* restrict O) {
  const int c = get_global_id(0), f = get_global_id(1), t = get_global_id(2);
  const int i = (t * F + f) * C;
  const float4 v = vload4(c, X + i) + vload4(c, Z + i);
  __global float* o = O + (t * C + c * 4) * F + f;
  o[0] = v.x; o[F] = v.y; o[2 * F] = v.z; o[3 * F] = v.w;
}

// ---------------------------------------------------------------- zipformer.py, scaling.py
// BiasNorm: x * mean((x - bias)^2)^-0.5 * scale over channels. One row per work-item.
__kernel void bias_norm(__global float* restrict X, int C, __global const float* restrict bias, float scale) {
  __global float* x = X + get_global_id(0) * C;
  const int C4 = C / 4;
  float4 s = (float4)(0.0f);
  for (int c = 0; c < C4; c++) { const float4 d = vload4(c, x) - vload4(c, bias); s += d * d; }
  const float sc = scale / sqrt((s.x + s.y + s.z + s.w) / (float)C);
  for (int c = 0; c < C4; c++) vstore4(vload4(c, x) * sc, c, x);
}

// scores[h, i, j] = q_i . k_j + p_i . P[(j - i) + T - 1, h], 4 x 4 scores per work-item.
// A = in_proj output [T, lda]: q at h*32, k at H*32 + h*32, p at 2*H*32 + h*4. P = linear_pos(pos_emb) [2T-1, H*4].
__kernel void attn_scores(__global const float* restrict A, int lda, int H, int T, __global const float* restrict P,
                          __global float* restrict S) {
  const int j0 = get_global_id(0) * 4, i0 = get_global_id(1) * 4, h = get_global_id(2);
  const int4 jj = min((int4)(j0, j0 + 1, j0 + 2, j0 + 3), T - 1), ii = min((int4)(i0, i0 + 1, i0 + 2, i0 + 3), T - 1);
  __global const float* q = A + h * 32;
  __global const float* k = A + (H + h) * 32;
  __global const float* pp = A + H * 64 + h * 4;
  const int4 qo = ii * lda, ko = jj * lda;
  float4 s0 = (float4)(0.0f), s1 = s0, s2 = s0, s3 = s0;
  for (int d = 0; d < 32; d += 4) {
    const float4 k0 = vload4(0, k + ko.x + d), k1 = vload4(0, k + ko.y + d), k2 = vload4(0, k + ko.z + d), k3 = vload4(0, k + ko.w + d);
    const float4 c0 = (float4)(k0.x, k1.x, k2.x, k3.x), c1 = (float4)(k0.y, k1.y, k2.y, k3.y);
    const float4 c2 = (float4)(k0.z, k1.z, k2.z, k3.z), c3 = (float4)(k0.w, k1.w, k2.w, k3.w);
#define QROW(s, o) { const float4 v = vload4(0, q + o + d); s += v.x * c0; s += v.y * c1; s += v.z * c2; s += v.w * c3; }
    QROW(s0, qo.x) QROW(s1, qo.y) QROW(s2, qo.z) QROW(s3, qo.w)
  }
  const int n = min(4, T - j0);
#define OUTROW(s, i, r)                                                                                \
  if (i0 + r < T) {                                                                                    \
    const float4 p = vload4(0, pp + i * lda);                                                          \
    __global const float* e = P + ((j0 - i + T - 1) * H + h) * 4;                                      \
    __global float* o = S + (h * T + i) * T + j0;                                                      \
    s.x += dot(p, vload4(0, e));                                                                       \
    if (n > 1) s.y += dot(p, vload4(H, e));                                                            \
    if (n > 2) s.z += dot(p, vload4(2 * H, e));                                                        \
    if (n > 3) { s.w += dot(p, vload4(3 * H, e)); vstore4(s, 0, o); }                                  \
    else { o[0] = s.x; if (n > 1) o[1] = s.y; if (n > 2) o[2] = s.z; }                                 \
  }
  OUTROW(s0, ii.x, 0) OUTROW(s1, ii.y, 1) OUTROW(s2, ii.z, 2) OUTROW(s3, ii.w, 3)
}

// softmax over rows of length T, one row per work-item
__kernel void softmax_rows(__global float* restrict S, int T) {
  __global float* s = S + get_global_id(0) * T;
  const int T4 = T / 4;
  float4 m4 = (float4)(-3.0e38f);
  for (int j = 0; j < T4; j++) m4 = fmax(m4, vload4(j, s));
  float mx = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
  for (int j = T4 * 4; j < T; j++) mx = fmax(mx, s[j]);
  float4 e4 = (float4)(0.0f);
  float sum = 0.0f;
  for (int j = 0; j < T4; j++) { const float4 e = exp(vload4(j, s) - mx); vstore4(e, j, s); e4 += e; }
  for (int j = T4 * 4; j < T; j++) { const float e = exp(s[j] - mx); s[j] = e; sum += e; }
  const float inv = 1.0f / (sum + e4.x + e4.y + e4.z + e4.w);
  for (int j = 0; j < T4; j++) vstore4(vload4(j, s) * inv, j, s);
  for (int j = T4 * 4; j < T; j++) s[j] *= inv;
}

// O[i, h*D + d] = sum_j S[h, i, j] V[j, h*D + d], times G[i, goff + d] for NonlinAttention. 4 rows x 4 columns per
// work-item, so each value is read once for 4 rows.
__kernel void attn_apply(__global const float* restrict S, int T, __global const float* restrict V, int ld, int D,
                         __global float* restrict O, __global const float* restrict G, int ldg, int goff,
                         int has_gate) {
  const int d = get_global_id(0) * 4, i0 = get_global_id(1) * 4, h = get_global_id(2);
  const int4 so = min((int4)(i0, i0 + 1, i0 + 2, i0 + 3), T - 1) * T;
  __global const float* s = S + h * T * T;
  __global const float* v = V + h * D + d;
  float4 a0 = (float4)(0.0f), a1 = a0, a2 = a0, a3 = a0;
  int j = 0;
  for (; j + 4 <= T; j += 4, v += 4 * ld) {
    const float4 v0 = vload4(0, v), v1 = vload4(0, v + ld), v2 = vload4(0, v + 2 * ld), v3 = vload4(0, v + 3 * ld);
#define AROW(a, o) { const float4 w = vload4(0, s + o + j); a += w.x * v0; a += w.y * v1; a += w.z * v2; a += w.w * v3; }
    AROW(a0, so.x) AROW(a1, so.y) AROW(a2, so.z) AROW(a3, so.w)
  }
  for (; j < T; j++, v += ld) {
    const float4 v0 = vload4(0, v);
    a0 += s[so.x + j] * v0; a1 += s[so.y + j] * v0; a2 += s[so.z + j] * v0; a3 += s[so.w + j] * v0;
  }
#define AOUT(a, r)                                                                                     \
  if (i0 + r < T) {                                                                                    \
    if (has_gate) a *= vload4(0, G + (i0 + r) * ldg + goff + d);                                       \
    vstore4(a, 0, O + (i0 + r) * ld + h * D + d);                                                      \
  }
  AOUT(a0, 0) AOUT(a1, 1) AOUT(a2, 2) AOUT(a3, 3)
}

// NonlinAttention: in_proj -> s, x, y (each C); x * tanh(s)
__kernel void glu_tanh(__global const float* restrict A, int C, __global float* restrict O) {
  const int c = get_global_id(0), t = get_global_id(1);
  __global const float* a = A + t * 3 * C;
  vstore4(vload4(c, a + C) * tanh(vload4(c, a)), c, O + t * C);
}

// ConvolutionModule: in_proj -> x, s (each C); x * sigmoid(s)
__kernel void glu_sigmoid(__global const float* restrict A, int C, __global float* restrict O) {
  const int c = get_global_id(0), t = get_global_id(1);
  __global const float* a = A + t * 2 * C;
  vstore4(vload4(c, a) / (1.0f + exp(-vload4(c, a + C))), c, O + t * C);
}

// ChunkCausalDepthwiseConv1d with one chunk = the whole clip, then SwooshR. 4 channels per work-item.
// Causal kernel (K+1)/2 over x[t-K/2 .. t]; chunkwise kernel K, pad K/2, times the edge scale.
// Weights are transposed by the converter: cw [(K+1)/2][C], kw [K][C], scl [2][K][C].
__kernel void dwconv1d(__global const float* restrict X, int C, int T, int K, __global const float* restrict cw,
                       __global const float* restrict cb, __global const float* restrict kw,
                       __global const float* restrict kb, __global const float* restrict scl,
                       __global float* restrict O) {
  const int c = get_global_id(0) * 4, t = get_global_id(1);
  const int hk = (K + 1) / 2, t0 = t - K / 2;
  float4 xc = vload4(0, cb + c), xk = vload4(0, kb + c);
  for (int k = max(0, -t0); k < K && t0 + k < T; k++) {
    const float4 x = vload4(0, X + (t0 + k) * C + c);
    if (k < hk) xc += vload4(0, cw + k * C + c) * x;
    xk += vload4(0, kw + k * C + c) * x;
  }
  float4 sc = (float4)(1.0f);
  if (t < K) sc += vload4(0, scl + t * C + c);
  if (t >= T - K) sc += vload4(0, scl + (K + t - (T - K)) * C + c);
  vstore4(swoosh_r4(xk * sc + xc), 0, O + t * C + c);
}

// BypassModule: X = orig + (X - orig) * scale
__kernel void bypass(__global float* restrict X, __global const float* restrict orig,
                     __global const float* restrict scale, int C) {
  const int c = get_global_id(0), t = get_global_id(1);
  const float4 o = vload4(c, orig + t * C), x = vload4(c, X + t * C);
  vstore4(o + (x - o) * vload4(c, scale), c, X + t * C);
}

// SimpleDownsample: O[t] = sum_k w[k] X[min(t*ds + k, T-1)]
__kernel void downsample(__global const float* restrict X, int C, int T, int ds, __global const float* restrict w,
                         __global float* restrict O) {
  const int c = get_global_id(0), t = get_global_id(1);
  float4 acc = (float4)(0.0f);
  for (int k = 0; k < ds; k++) acc += w[k] * vload4(c, X + min(t * ds + k, T - 1) * C);
  vstore4(acc, c, O + t * C);
}

// SimpleUpsample + out_combiner bypass: O = orig + (Y[t/ds] - orig) * scale
__kernel void upsample_bypass(__global const float* restrict Y, int ds, __global const float* restrict orig,
                              __global const float* restrict scale, int C, __global float* restrict O) {
  const int c = get_global_id(0), t = get_global_id(1);
  const float4 o = vload4(c, orig + t * C);
  vstore4(o + (vload4(c, Y + (t / ds) * C) - o) * vload4(c, scale), c, O + t * C);
}

// columns [c0, c0 + width) of S (row length lds) into columns from d0 of D; zeros past the end of S (convert_num_channels)
__kernel void copy_cols(__global const float* restrict S, int lds, int c0, __global float* restrict D, int ldd, int d0) {
  const int c = get_global_id(0) * 4, t = get_global_id(1);
  vstore4(c0 + c < lds ? vload4(0, S + t * lds + c0 + c) : (float4)(0.0f), 0, D + t * ldd + d0 + c);
}

// X[t] += E[row]: the language embedding
__kernel void add_row(__global float* restrict X, __global const float* restrict E, int row, int C) {
  const int c = get_global_id(0), t = get_global_id(1);
  vstore4(vload4(c, X + t * C) + vload4(c, E + row * C), c, X + t * C);
}

// ---------------------------------------------------------------- decoder.py and modified beam search
// The search state lives on the GPU, so a frame needs no answer from the CPU. St holds 8 ints for each of the 4
// hypothesis slots: 0-1 the context tokens (-1: none), 2 the bits of the log-prob, 3-4 a 64-bit hash of the tokens so
// far (equal hash = same text), 5 length, 6 in use. The CPU reads the history H [frames][4] = parent * 65536 + token
// once at the end.
#define SLOTS 4
#define FIELDS 8

// Embedding of the 2 context tokens, grouped Conv1d(C, C, k=2, groups=C/4), ReLU
__kernel void dec_embed_conv(__global const int* restrict St, __global const float* restrict E,
                             __global const float* restrict Wc, __global float* restrict O, int C) {
  const int g = get_global_id(0), h = get_global_id(1);
  if (!St[h * FIELDS + 6]) return;
  float4 acc = (float4)(0.0f);
  __global const float* w = Wc + g * 32;  // [4 channels][4 inputs][2 taps]
  for (int k = 0; k < 2; k++) {
    const int tok = St[h * FIELDS + k];
    if (tok < 0) continue;
    const float4 e = vload4(g, E + tok * C);
    for (int i = 0; i < 4; i++) {
      const float8 r = vload8(i, w);
      const float4 v = k ? r.odd : r.even;
      const float p = dot(v, e);
      if (i == 0) acc.x += p; else if (i == 1) acc.y += p; else if (i == 2) acc.z += p; else acc.w += p;
    }
  }
  vstore4(fmax(acc, (float4)(0.0f)), g, O + h * C);
}

// Per hypothesis: log_softmax over the language's V tokens and the best 4, (value desc, index asc). One pass finds the
// 4 best and the maximum, a second the sum. WG is a power of two, at most what the GPU allows; V % 4 == 0.
#ifndef WG
#define WG 64
#endif
#define BETTER(a, ia, b, ib) ((a) > (b) || ((a) == (b) && (ia) < (ib)))
__kernel void topk4(__global const float* restrict L, int V, __global const int* restrict St,
                    __global float* restrict outv, __global int* restrict outi) {
  const int r = get_group_id(0), l = get_local_id(0);
  __global const float* x = L + r * V;
  __local float4 redv[WG];
  __local int4 redi[WG];
  __local float red[WG];
  const int on = St[r * FIELDS + 6];
  float4 v = (float4)(-3.0e38f);
  int4 id = (int4)(0x7fffffff);
#define INSERT(a, ia)                                                                                  \
  if (BETTER(a, ia, v.w, id.w)) {                                                                      \
    if (BETTER(a, ia, v.x, id.x)) { v = (float4)(a, v.xyz); id = (int4)(ia, id.xyz); }                 \
    else if (BETTER(a, ia, v.y, id.y)) { v = (float4)(v.x, a, v.yz); id = (int4)(id.x, ia, id.yz); }   \
    else if (BETTER(a, ia, v.z, id.z)) { v = (float4)(v.xy, a, v.z); id = (int4)(id.xy, ia, id.z); }   \
    else { v.w = a; id.w = ia; }                                                                       \
  }
  for (int j = l; on && j < V; j += WG) { const float a = x[j]; INSERT(a, j) }
  redv[l] = v; redi[l] = id;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int k = WG / 2; k > 0; k >>= 1) {
    if (l < k) {
      const float4 w = redv[l + k];
      const int4 iw = redi[l + k];
      INSERT(w.x, iw.x) INSERT(w.y, iw.y) INSERT(w.z, iw.z) INSERT(w.w, iw.w)
      redv[l] = v; redi[l] = id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float4 bv = redv[0];
  const int4 bi = redi[0];
  float4 s4 = (float4)(0.0f);
  for (int j = l * 4; on && j < V; j += WG * 4) s4 += exp(vload4(0, x + j) - bv.x);
  red[l] = s4.x + s4.y + s4.z + s4.w;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int k = WG / 2; k > 0; k >>= 1) {
    if (l < k) red[l] += red[l + k];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) {
    vstore4(bv + (as_float(St[r * FIELDS + 2]) - (bv.x + log(red[0]))), r, outv);
    vstore4(bi, r, outi);
  }
}

// One frame of icefall's modified_beam_search: the best `beam` of all candidates, where candidates with the same text
// are joined (logaddexp). ids maps the language's tokens to the vocabulary; 0 is the blank. One work-item.
__kernel void beam_step(__global const float* restrict cv, __global const int* restrict ci, __global const int* restrict ids,
                        __global int* restrict St, __global int* restrict Hist, int beam, int frame) {
  int st[SLOTS * FIELDS], used[SLOTS], nw[SLOTS * FIELDS], hist[SLOTS], n = 0;
  for (int i = 0; i < SLOTS * FIELDS; i++) { st[i] = St[i]; nw[i] = 0; }
  for (int i = 0; i < SLOTS; i++) { used[i] = 0; hist[i] = -1; }
  for (int s = 0; s < beam; s++) {
    int bh = -1;
    float bv = 0.0f;
    for (int h = 0; h < SLOTS; h++) {  // each row is sorted; the first row wins a tie, like torch.topk
      if (!st[h * FIELDS + 6] || used[h] >= beam) continue;
      const float v = cv[h * 4 + used[h]];
      if (bh < 0 || v > bv) { bh = h; bv = v; }
    }
    if (bh < 0) break;
    const int tok = ids[ci[bh * 4 + used[bh]]];
    used[bh]++;
    __private int* p = st + bh * FIELDS;
    int c0 = p[0], c1 = p[1], len = p[5];
    uint h0 = (uint)p[3], h1 = (uint)p[4];
    if (tok) {
      c0 = c1; c1 = tok; len++;
      h0 = (h0 ^ (uint)tok) * 16777619u; h0 ^= h0 >> 15;
      h1 = (h1 + (uint)tok + 1u) * 2654435761u; h1 ^= h1 >> 13;
    }
    int m = 0;
    while (m < n && !(nw[m * FIELDS + 3] == (int)h0 && nw[m * FIELDS + 4] == (int)h1 && nw[m * FIELDS + 5] == len)) m++;
    __private int* o = nw + m * FIELDS;
    if (m < n) {
      const float a = as_float(o[2]);
      o[2] = as_int(fmax(a, bv) + log(1.0f + exp(-fabs(a - bv))));
    } else {
      o[0] = c0; o[1] = c1; o[2] = as_int(bv); o[3] = (int)h0; o[4] = (int)h1; o[5] = len; o[6] = 1;
      hist[n++] = bh * 65536 + tok;
    }
  }
  for (int i = 0; i < SLOTS * FIELDS; i++) St[i] = nw[i];
  for (int i = 0; i < SLOTS; i++) Hist[frame * SLOTS + i] = hist[i];
}
