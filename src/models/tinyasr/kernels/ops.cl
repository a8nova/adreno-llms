// Everything around the matrix products: fbank, subsampling convs, attention, conv modules, norms, beam step.
// fp32 throughout. Only topk4 (36 bytes x WG) and beam_step (one work-item) use local memory; every other kernel runs
// with any work-group size. T = time steps, C = channels (always a multiple of 4), buffers are [T, C] row-major.

inline float4 swoosh_r4(float4 x) {
  const float4 z = x - 1.0f;
  return fmax(z, (float4)(0.0f)) + log(1.0f + exp(-fabs(z))) - 0.08f * x - 0.313261687f;
}

// zapformer_modules.py swash
inline float4 swash4(float4 x) {
  const float4 z = 4.0f * x - 1.0f;
  return 0.25f * (fmax(z, (float4)(0.0f)) + log(1.0f + exp(-fabs(z)))) - 0.08f * x - 0.07831542175f;
}

// ---------------------------------------------------------------- fbank (lhotse Fbank, snip_edges=False)
// One 10 ms frame per work-item: 400 reflect-padded samples, DC removed, pre-emphasis 0.97, povey window. Frame 0 starts
// at sample `first`: -120 = -(400 - 160) / 2 at the start of a recording.
__kernel void fb_frame(__global const float* restrict wav, int N, int first, __global const float* restrict win,
                       __global float* restrict O) {
  const int f = get_global_id(0);
  const int p0 = f * 160 + first;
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
// First 3x3 conv (1 -> C channels, frequency padded by 1) + SwooshR or Swash, X [H, Wd], Y [H - 2, Wd, C], W packed [C/4][9][4]
__kernel void conv_first(__global const float* restrict X, int Wd, __global const float* restrict W,
                         __global const float* restrict B, int C, int swash, __global float* restrict Y) {
  const int cg = get_global_id(0), ox = get_global_id(1), oy = get_global_id(2);
  __global const float* w = W + cg * 36;
  float4 acc = vload4(cg, B);
  for (int ky = 0; ky < 3; ky++)
    for (int kx = 0; kx < 3; kx++) {
      const int x = ox - 1 + kx;
      if (x >= 0 && x < Wd) acc += X[(oy + ky) * Wd + x] * vload4(ky * 3 + kx, w);
    }
  vstore4(swash ? swash4(acc) : swoosh_r4(acc), 0, Y + (oy * Wd + ox) * C + cg * 4);
}

// The other 3x3 convs are matrix products of their patches: X [H, Wd, C] -> O [Hout * Wout, 9 C], no padding
__kernel void patches(__global const float* restrict X, int C, int Wd, int Wout, int SH, int SW, __global float* restrict O) {
  const int i = get_global_id(0), ky = get_global_id(1), p = get_global_id(2);
  const int oy = p / Wout, ox = p % Wout;
  vstore4(vload4(i, X + ((oy * SH + ky) * Wd + ox * SW) * C), i, O + (p * 3 + ky) * 3 * C);
}

// ConvNeXt's depthwise 7x7 on [H, Wd, C], rows from y0 on, 4 channels per work-item, W transposed to [49][C]
__kernel void dwconv7x7(__global const float* restrict X, int C, int H, int Wd, __global const float* restrict W,
                        __global const float* restrict B, int y0, __global float* restrict Y) {
  const int c = get_global_id(0) * 4, ox = get_global_id(1), row = get_global_id(2), oy = y0 + row;
  float4 acc = vload4(0, B + c);
  const int kx0 = max(0, 3 - ox), kx1 = min(7, Wd + 3 - ox);
  for (int ky = max(0, 3 - oy); ky < min(7, H + 3 - oy); ky++) {
    __global const float* in = X + (oy + ky - 3) * Wd * C + (ox - 3) * C + c;
    __global const float* w = W + ky * 7 * C + c;
    for (int kx = kx0; kx < kx1; kx++) acc += vload4(0, w + kx * C) * vload4(0, in + kx * C);
  }
  vstore4(acc, 0, Y + (row * Wd + ox) * C + c);
}

// ConvNeXt output X + its bypass Z (rows from z0 on), both [T, F, C] -> [T, C * F], what encoder_embed.out reads
__kernel void embed_reshape(__global const float* restrict X, __global const float* restrict Z, int z0, int C, int F,
                            __global float* restrict O) {
  const int c = get_global_id(0), f = get_global_id(1), t = get_global_id(2);
  const int i = (t * F + f) * C;
  const float4 v = vload4(c, X + i) + vload4(c, Z + z0 * F * C + i);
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

// Live transcription encodes one chunk at a time. What later chunks need of a layer (keys, values, inputs of the
// convolutions) stays in buffers where the chunk's rows start at row `at` and the past stands before them. Attention
// looks at S rows from row `lo` on: up to left_context of the past and the chunk. For a whole recording at = lo = 0.

// scores[h, i, j] = q_i . k_j + p_i . P[(j - i) + mid, h], 4 x 4 scores per work-item. QD: query and key size per head.
// A = in_proj output [T, lda]: q at h*QD, k at (H + h)*QD, p at 2*H*QD + h*4. P [.., H*4]: the layer's position table.
#ifndef QD
#define QD 32
#endif
__kernel void attn_scores(__global const float* restrict A, int lda, int H, int at, int T, int lo, int S,
                          __global const float* restrict P, int mid, __global float* restrict O) {
  const int j0 = get_global_id(0) * 4, i0 = get_global_id(1) * 4, h = get_global_id(2);
  const int4 jj = min((int4)(j0, j0 + 1, j0 + 2, j0 + 3), S - 1), ii = min((int4)(i0, i0 + 1, i0 + 2, i0 + 3), T - 1);
  __global const float* q = A + at * lda + h * QD;
  __global const float* k = A + lo * lda + (H + h) * QD;
  __global const float* pp = A + at * lda + H * 2 * QD + h * 4;
  const int4 qo = ii * lda, ko = jj * lda;
  float4 s0 = (float4)(0.0f), s1 = s0, s2 = s0, s3 = s0;
  for (int d = 0; d < QD; d += 4) {
    const float4 k0 = vload4(0, k + ko.x + d), k1 = vload4(0, k + ko.y + d), k2 = vload4(0, k + ko.z + d), k3 = vload4(0, k + ko.w + d);
    const float4 c0 = (float4)(k0.x, k1.x, k2.x, k3.x), c1 = (float4)(k0.y, k1.y, k2.y, k3.y);
    const float4 c2 = (float4)(k0.z, k1.z, k2.z, k3.z), c3 = (float4)(k0.w, k1.w, k2.w, k3.w);
#define QROW(s, o) { const float4 v = vload4(0, q + o + d); s += v.x * c0; s += v.y * c1; s += v.z * c2; s += v.w * c3; }
    QROW(s0, qo.x) QROW(s1, qo.y) QROW(s2, qo.z) QROW(s3, qo.w)
  }
  const int n = min(4, S - j0);
#define OUTROW(s, i, r)                                                                                \
  if (i0 + r < T) {                                                                                    \
    const float4 p = vload4(0, pp + i * lda);                                                          \
    __global const float* e = P + ((j0 - i + mid) * H + h) * 4;                                        \
    __global float* o = O + (h * T + i) * S + j0;                                                      \
    s.x += dot(p, vload4(0, e));                                                                       \
    if (n > 1) s.y += dot(p, vload4(H, e));                                                            \
    if (n > 2) s.z += dot(p, vload4(2 * H, e));                                                        \
    if (n > 3) { s.w += dot(p, vload4(3 * H, e)); vstore4(s, 0, o); }                                  \
    else { o[0] = s.x; if (n > 1) o[1] = s.y; if (n > 2) o[2] = s.z; }                                 \
  }
  OUTROW(s0, ii.x, 0) OUTROW(s1, ii.y, 1) OUTROW(s2, ii.z, 2) OUTROW(s3, ii.w, 3)
}

// softmax over the first T values of rows of length ld (the rest becomes 0), one row per work-item
__kernel void softmax_rows(__global float* restrict S, int ld, int T) {
  __global float* s = S + get_global_id(0) * ld;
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
  for (int j = T; j < ld; j++) s[j] = 0.0f;
}

// O[i, h*D + d] = sum_j A[h, i, j] V[lo + j, h*D + d], times G[i, goff + d] for NonlinAttention. 4 rows x 4 columns per
// work-item, so each value is read once for 4 rows.
__kernel void attn_apply(__global const float* restrict A, int T, int S, __global const float* restrict V, int ld, int lo, int D,
                         __global float* restrict O, __global const float* restrict G, int ldg, int goff,
                         int has_gate) {
  const int d = get_global_id(0) * 4, i0 = get_global_id(1) * 4, h = get_global_id(2);
  const int4 so = min((int4)(i0, i0 + 1, i0 + 2, i0 + 3), T - 1) * S;
  __global const float* s = A + h * T * S;
  __global const float* v = V + lo * ld + h * D + d;
  float4 a0 = (float4)(0.0f), a1 = a0, a2 = a0, a3 = a0;
  int j = 0;
  for (; j + 4 <= S; j += 4, v += 4 * ld) {
    const float4 v0 = vload4(0, v), v1 = vload4(0, v + ld), v2 = vload4(0, v + 2 * ld), v3 = vload4(0, v + 3 * ld);
#define AROW(a, o) { const float4 w = vload4(0, s + o + j); a += w.x * v0; a += w.y * v1; a += w.z * v2; a += w.w * v3; }
    AROW(a0, so.x) AROW(a1, so.y) AROW(a2, so.z) AROW(a3, so.w)
  }
  for (; j < S; j++, v += ld) {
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
__kernel void glu_tanh(__global const float* restrict A, int C, int at, __global float* restrict O) {
  const int c = get_global_id(0), t = get_global_id(1);
  __global const float* a = A + t * 3 * C;
  vstore4(vload4(c, a + C) * tanh(vload4(c, a)), c, O + (at + t) * C);
}

// x * sigmoid(s) with x and s the first two C columns of A
__kernel void glu_sigmoid(__global const float* restrict A, int lda, int C, int at, __global float* restrict O) {
  const int c = get_global_id(0), t = get_global_id(1);
  __global const float* a = A + t * lda;
  vstore4(vload4(c, a) / (1.0f + exp(-vload4(c, a + C))), c, O + (at + t) * C);
}

// ChunkCausalDepthwiseConv1d on one chunk (or the whole clip), then SwooshR. 4 channels per work-item.
// Causal kernel (K+1)/2 over x[t-K/2 .. t], the past included; chunkwise kernel K, pad K/2, times the edge scale.
// Weights are transposed by the converter: cw [(K+1)/2][C], kw [K][C], scl [2][K][C].
__kernel void dwconv1d(__global const float* restrict X, int C, int at, int T, int K, __global const float* restrict cw,
                       __global const float* restrict cb, __global const float* restrict kw,
                       __global const float* restrict kb, __global const float* restrict scl,
                       __global float* restrict O) {
  const int c = get_global_id(0) * 4, t = get_global_id(1);
  const int hk = (K + 1) / 2, t0 = t - K / 2;
  float4 xc = vload4(0, cb + c), xk = vload4(0, kb + c);
  for (int k = max(0, -at - t0); k < K && t0 + k < T; k++) {
    const float4 x = vload4(0, X + (at + t0 + k) * C + c);
    if (k < hk) xc += vload4(0, cw + k * C + c) * x;
    if (t0 + k >= 0) xk += vload4(0, kw + k * C + c) * x;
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

// ---------------------------------------------------------------- zapformer.py, zapformer_modules.py
// RmsNorm: O = X * scale / sqrt(mean(X^2) + eps^2), one row per work-item
__kernel void rms_norm(__global const float* restrict X, int C, float eps, float scale, __global float* restrict O) {
  const int t = get_global_id(0), C4 = C / 4;
  __global const float* x = X + t * C;
  float4 s = (float4)(0.0f);
  for (int c = 0; c < C4; c++) { const float4 v = vload4(c, x); s += v * v; }
  const float sc = scale / sqrt((s.x + s.y + s.z + s.w) / (float)C + eps * eps);
  for (int c = 0; c < C4; c++) vstore4(vload4(c, x) * sc, c, O + t * C);
}

// Causal depthwise conv over X[t-K+1 .. t], X [T, ldx] with C columns, W transposed to [K][C]. Rows of the chunk from S on
// (filled-up frames) count as 0.
__kernel void dwconv_causal(__global const float* restrict X, int ldx, int C, int at, int S, int K, __global const float* restrict W,
                            __global float* restrict O) {
  const int c = get_global_id(0) * 4, t = get_global_id(1), t0 = t - K + 1;
  float4 a = (float4)(0.0f);
  for (int k = max(0, -at - t0); k < K && t0 + k < S; k++) a += vload4(0, W + k * C + c) * vload4(0, X + (at + t0 + k) * ldx + c);
  vstore4(a, 0, O + t * C + c);
}

// WeightedMean and the output gate: O[t] = (O[t] + w * mean(V[0 .. t])) * sigmoid(A[t, goff ..]), then SiLU for the conv
// module. Rows of V from S on count as 0. The running sum goes in blocks: block_sum adds up BLOCK rows of V, and a
// work-item of mean_gate starts with the sum of the blocks before its own. Live (seen >= 0: the frames before this chunk):
// at most BLOCK rows, no block_sum, and B carries the sum from chunk to chunk.
#define BLOCK 32
__kernel void block_sum(__global const float* restrict V, int ldv, int C, int S, __global float* restrict B) {
  const int c = get_global_id(0) * 4, b = get_global_id(1);
  float4 sum = (float4)(0.0f);
  for (int t = b * BLOCK; t < min((b + 1) * BLOCK, S); t++) sum += vload4(0, V + t * ldv + c);
  vstore4(sum, 0, B + b * C + c);
}
__kernel void mean_gate(__global const float* restrict V, int ldv, int C, int at, int T, int S, int seen, __global float* restrict B,
                        __global const float* restrict w, __global const float* restrict A, int lda, int goff, int silu,
                        __global float* restrict O) {
  const int c = get_global_id(0) * 4, b = get_global_id(1);
  const float4 wc = vload4(0, w + c);
  float4 sum = seen > 0 ? vload4(0, B + c) : (float4)(0.0f);
  for (int i = 0; i < b; i++) sum += vload4(0, B + i * C + c);
  for (int t = b * BLOCK; t < min((b + 1) * BLOCK, T); t++) {
    if (t < S) sum += vload4(0, V + (at + t) * ldv + c);
    float4 v = vload4(0, O + t * C + c) + sum / (float)(max(seen, 0) + t + 1) * wc;
    v /= 1.0f + exp(-vload4(0, A + t * lda + goff + c));
    if (silu) v /= 1.0f + exp(-v);
    vstore4(v, 0, O + t * C + c);
  }
  if (seen >= 0) vstore4(sum, 0, B + c);
}

// End of a layer: X = orig + (X - orig) / 4, then CausalSequenceNorm, whose scale at t comes from the energy of the frames
// up to t. layer_energy makes the mean square of each row, energy_scale (one work-item) the scales, layer_out applies
// them, clamps, and adds the layer's part r * X to the stack's sum.
__kernel void layer_energy(__global float* restrict X, __global const float* restrict orig, int C, __global float* restrict E) {
  const int t = get_global_id(0);
  __global float* x = X + t * C;
  float4 s = (float4)(0.0f);
  for (int c = 0; c < C / 4; c++) {
    const float4 o = vload4(c, orig + t * C), v = o + (vload4(c, x) - o) * 0.25f;
    s += v * v;
    vstore4(v, c, x);
  }
  E[t] = (s.x + s.y + s.z + s.w) / (float)C;
}
__kernel void energy_scale(__global float* restrict E, int T, int seen, __global float* restrict carry, float scale, float offset,
                           float rms, float frames) {
  float s = seen > 0 ? carry[0] : 0.0f;
  for (int t = 0; t < T; t++) {
    s += E[t];
    E[t] = scale * sqrt((frames + (float)(max(seen, 0) + t + 1)) / (s + frames * rms * rms)) + offset;
  }
  if (seen >= 0) carry[0] = s;
}
__kernel void layer_out(__global float* restrict X, __global const float* restrict E, int C, float r, __global float* restrict Sum) {
  const int c = get_global_id(0), t = get_global_id(1);
  const float4 v = clamp(vload4(c, X + t * C) * E[t], -5.0f, 5.0f);
  vstore4(v, c, X + t * C);
  vstore4(vload4(c, Sum + t * C) + r * v, c, Sum + t * C);
}
// Start of a stack: Sum = r * X, X *= scale
__kernel void stack_in(__global float* restrict X, int C, float scale, float r, __global float* restrict Sum) {
  const int c = get_global_id(0), t = get_global_id(1);
  const float4 v = vload4(c, X + t * C);
  vstore4(v * scale, c, X + t * C);
  vstore4(v * r, c, Sum + t * C);
}

// ---------------------------------------------------------------- decoder.py and the beam search
// The search state lives on the GPU, so a step needs no answer from the CPU. St holds 16 ints for each of the 4
// hypothesis slots: 0-5 the context tokens (-1: none), 6 the bits of the log-prob, 7-8 a 64-bit hash of the tokens so
// far (equal hash = same text), 9 length, 10 in use, 11 its encoder frame, 12 tokens so far in this frame, 13 the slot
// it came from, 14 whether the last step added a token. The CPU reads the history H [steps][4] = parent * 65536 +
// token once at the end.
#define SLOTS 4
#define FIELDS 16

// The token embeddings are fp32, or 8 bits with one scale per token
#ifdef EMB8
typedef char emb_t;
#define EMBED(tok) (convert_float4(vload4(g, E + (tok) * C)) * vload_half(tok, Es))
#else
typedef float emb_t;
#define EMBED(tok) vload4(g, E + (tok) * C)
#endif

// Embedding of the context tokens, grouped Conv1d(C, C, k = K1, groups = C / 4), ReLU -> the last position in O.
// Wc [C/4][K1][4 inputs][4 channels]. With K2 > 0 also the depthwise conv (K2 taps, Dw [K2][C]) over all positions -> O2.
__kernel void dec_conv(__global const int* restrict St, __global const emb_t* restrict E, __global const half* restrict Es,
                       __global const float* restrict Wc,
                       int ctx, int K1, int C, __global float* restrict O, int ldo, int K2,
                       __global const float* restrict Dw, __global const float* restrict Db, __global float* restrict O2) {
  const int g = get_global_id(0), h = get_global_id(1);
  if (!St[h * FIELDS + 10]) return;
  float4 last = (float4)(0.0f), sum = (float4)(0.0f);
  for (int p = 0; p + K1 <= ctx; p++) {
    float4 acc = (float4)(0.0f);
    for (int k = 0; k < K1; k++) {
      const int tok = St[h * FIELDS + p + k];
      if (tok < 0) continue;
      const float4 e = EMBED(tok);
      const float16 w = vload16(g * K1 + k, Wc);
      acc += e.x * w.s0123; acc += e.y * w.s4567; acc += e.z * w.s89ab; acc += e.w * w.scdef;
    }
    last = fmax(acc, (float4)(0.0f));
    if (K2 > 0) sum += last * vload4(g, Dw + p * C);
  }
  vstore4(last, g, O + h * ldo);
  if (K2 > 0) vstore4(sum + vload4(g, Db), g, O2 + h * C);
}

// Second conv's branch: X = conv2_in's output v, g (each C); O = v * silu(g), the rest of the decoder projection's input
__kernel void glu_silu(__global const float* restrict X, int C, __global float* restrict O, int ldo, int off) {
  const int c = get_global_id(0), h = get_global_id(1);
  const float4 v = vload4(c, X + h * 2 * C), g = vload4(c, X + (h * 2 + 1) * C);
  vstore4(v * g / (1.0f + exp(-g)), c, O + h * ldo + off);
}

// LSTM over all tokens so far. lstm_in fetches what the gates need, X = [embedding of the last token, h of the parent],
// and the parent's cell state; the gates are one matrix product; lstm_cell makes the new h and c, or keeps the parent's
// when the step was a blank. O: the second half of the decoder projection's input.
__kernel void lstm_in(__global const int* restrict St, __global const emb_t* restrict E, __global const half* restrict Es,
                      __global const float* restrict H,
                      __global const float* restrict Cell, int last, int C, __global float* restrict X, __global float* restrict Cp) {
  const int g = get_global_id(0), h = get_global_id(1);
  if (!St[h * FIELDS + 10]) return;
  const int from = St[h * FIELDS + 13];
  vstore4(EMBED(St[h * FIELDS + last]), g, X + h * 2 * C);
  vstore4(vload4(g, H + from * C), g, X + (h * 2 + 1) * C);
  vstore4(vload4(g, Cell + from * C), g, Cp + h * C);
}
inline float4 sigmoid4(float4 x) { return 1.0f / (1.0f + exp(-x)); }
__kernel void lstm_cell(__global const int* restrict St, __global const float* restrict G, __global const float* restrict X,
                        __global const float* restrict Cp, int C, __global float* restrict H, __global float* restrict Cell,
                        __global float* restrict O) {
  const int g = get_global_id(0), h = get_global_id(1);
  if (!St[h * FIELDS + 10]) return;
  float4 c = vload4(g, Cp + h * C), y = vload4(g, X + (h * 2 + 1) * C);
  if (St[h * FIELDS + 14]) {
    __global const float* a = G + h * 4 * C;
    c = sigmoid4(vload4(g, a + C)) * c + sigmoid4(vload4(g, a)) * tanh(vload4(g, a + 2 * C));
    y = sigmoid4(vload4(g, a + 3 * C)) * tanh(c);
  }
  vstore4(y, g, H + h * C);
  vstore4(c, g, Cell + h * C);
  vstore4(y, g, O + (h * 2 + 1) * C);
}

// The encoder frame each hypothesis is at: O[h] = X[frame of h]
__kernel void pick_rows(__global const int* restrict St, __global const float* restrict X, int T, int C, __global float* restrict O) {
  const int c = get_global_id(0), h = get_global_id(1);
  if (!St[h * FIELDS + 10]) return;
  vstore4(vload4(c, X + min(St[h * FIELDS + 11], T - 1) * C), c, O + h * C);
}

// Per hypothesis: log_softmax over the language's V tokens and the best 4, (value desc, index asc). One pass finds the
// 4 best and the maximum, a second the sum. ldl: row length of L. WG is a power of two, at most what the GPU allows; V % 4 == 0.
#ifndef WG
#define WG 64
#endif
#define BETTER(a, ia, b, ib) ((a) > (b) || ((a) == (b) && (ia) < (ib)))
__kernel void topk4(__global const float* restrict L, int ldl, int V, __global const int* restrict St,
                    __global float* restrict outv, __global int* restrict outi) {
  const int r = get_group_id(0), l = get_local_id(0);
  __global const float* x = L + r * ldl;
  __local float4 redv[WG];
  __local int4 redi[WG];
  __local float red[WG];
  const int on = St[r * FIELDS + 10];
  float v0 = -3.0e38f, v1 = v0, v2 = v0, v3 = v0;
  int i0 = 0x7fffffff, i1 = i0, i2 = i0, i3 = i0;
  // Scalars and selects on purpose: with float4 and nested branches Adreno's compiler (Razr 2020, S20) lost the 3rd best.
#define INSERT(a, ia) {                                                                                \
    const float x_ = (a);                                                                              \
    const int j_ = (ia);                                                                               \
    const bool c0 = BETTER(x_, j_, v0, i0), c1 = BETTER(x_, j_, v1, i1);                               \
    const bool c2 = BETTER(x_, j_, v2, i2), c3 = BETTER(x_, j_, v3, i3);                               \
    v3 = c2 ? v2 : c3 ? x_ : v3; i3 = c2 ? i2 : c3 ? j_ : i3;                                          \
    v2 = c1 ? v1 : c2 ? x_ : v2; i2 = c1 ? i1 : c2 ? j_ : i2;                                          \
    v1 = c0 ? v0 : c1 ? x_ : v1; i1 = c0 ? i0 : c1 ? j_ : i1;                                          \
    v0 = c0 ? x_ : v0; i0 = c0 ? j_ : i0;                                                              \
  }
  for (int j = l; on && j < V; j += WG) INSERT(x[j], j)
  redv[l] = (float4)(v0, v1, v2, v3); redi[l] = (int4)(i0, i1, i2, i3);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int k = WG / 2; k > 0; k >>= 1) {
    if (l < k) {
      const float4 w = redv[l + k];
      const int4 iw = redi[l + k];
      INSERT(w.x, iw.x) INSERT(w.y, iw.y) INSERT(w.z, iw.z) INSERT(w.w, iw.w)
      redv[l] = (float4)(v0, v1, v2, v3); redi[l] = (int4)(i0, i1, i2, i3);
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
    vstore4(bv + (as_float(St[r * FIELDS + 6]) - (bv.x + log(red[0]))), r, outv);
    vstore4(bi, r, outi);
  }
}

// One step of the search: the best `beam` of all candidates, where candidates with the same text at the same frame are
// joined (logaddexp). ids maps the language's tokens to the vocabulary; 0 is the blank. One work-item.
// nd = 0: icefall's modified_beam_search, every step moves one frame on. nd > 0 (a token-and-duration transducer): the
// logits after the V tokens score how many frames to move on, 0 to nd - 1 (parts = 2: in two parts, the second times 256). Each candidate takes the best one; a blank
// moves at least one frame, and so does the 10th token of a frame. A hypothesis at the last frame T just waits.
#define MAX_PER_FRAME 10
__kernel void beam_step(__global const float* restrict cv, __global const int* restrict ci, __global const int* restrict ids,
                        __global const float* restrict L, int ldl, int V, int nd, int parts, __global int* restrict St,
                        __global int* restrict Hist, int beam, int ctx, int T, int last, int step) {
  // Local, not private: private arrays of this size make the search 6 to 20 times slower on PowerVR DXT (Pixel 10).
  __local int st[SLOTS * FIELDS], nw[SLOTS * FIELDS], hist[SLOTS];
  __local float cs[SLOTS * 4];   // candidate scores, best first within a slot when nd = 0
  __local int dur[SLOTS * 2];    // frames to move on after a blank / a token
  int n = 0;
  for (int i = 0; i < SLOTS * FIELDS; i++) { st[i] = St[i]; nw[i] = 0; }
  if (!last) {   // live: a hypothesis stands at a frame that is still to come, so all wait
    int wait = 0;
    for (int h = 0; h < SLOTS; h++) if (st[h * FIELDS + 10] && st[h * FIELDS + 11] >= T) wait = 1;
    if (wait) {
      for (int h = 0; h < SLOTS; h++) {
        St[h * FIELDS + 13] = h;
        St[h * FIELDS + 14] = 0;
        Hist[step * SLOTS + h] = st[h * FIELDS + 10] ? h * 65536 : -1;
      }
      return;
    }
  }
  for (int h = 0; h < SLOTS; h++) {
    hist[h] = -1;
    dur[h * 2] = dur[h * 2 + 1] = 1;
    for (int j = 0; j < 4; j++) cs[h * 4 + j] = -INFINITY;
    __local const int* p = st + h * FIELDS;
    if (!p[10]) continue;
    if (p[11] >= T) { cs[h * 4] = as_float(p[6]); dur[h * 2] = dur[h * 2 + 1] = 0; continue; }
    float db = 0.0f, dt = 0.0f;
    if (nd > 0) {
      float d[8];
      for (int i = 0; i < nd; i++) d[i] = L[h * ldl + V + i] + (parts > 1 ? L[h * ldl + V + nd + i] / 256.0f : 0.0f);
      int b1 = 1;
      for (int i = 2; i < nd; i++) if (d[i] > d[b1]) b1 = i;
      const int b0 = p[12] < MAX_PER_FRAME - 1 && d[0] >= d[b1] ? 0 : b1;
      const float mx = fmax(d[0], d[b1]);
      float sum = 0.0f;
      for (int i = 0; i < nd; i++) sum += exp(d[i] - mx);
      const float lse = mx + log(sum);
      dur[h * 2] = b1; dur[h * 2 + 1] = b0;
      db = d[b1] - lse; dt = d[b0] - lse;
    }
    for (int j = 0; j < 4; j++) cs[h * 4 + j] = cv[h * 4 + j] + (ids[ci[h * 4 + j]] ? dt : db);
  }
  for (int s = 0; s < beam; s++) {
    int b = -1;
    for (int i = 0; i < SLOTS * 4; i++) if (cs[i] > -INFINITY && (b < 0 || cs[i] > cs[b])) b = i;  // the first wins a tie, like torch.topk
    if (b < 0) break;
    const float bv = cs[b];
    cs[b] = -INFINITY;
    const int bh = b / 4;
    __local const int* p = st + bh * FIELDS;
    const int tok = p[11] >= T ? 0 : ids[ci[b]], move = dur[bh * 2 + (tok ? 1 : 0)];
    int len = p[9];
    uint h0 = (uint)p[7], h1 = (uint)p[8];
    if (tok) {
      len++;
      h0 = (h0 ^ (uint)tok) * 16777619u; h0 ^= h0 >> 15;
      h1 = (h1 + (uint)tok + 1u) * 2654435761u; h1 ^= h1 >> 13;
    }
    const int t = last ? min(p[11] + move, T) : p[11] + move;
    int m = 0;
    while (m < n && !(nw[m * FIELDS + 7] == (int)h0 && nw[m * FIELDS + 8] == (int)h1 && nw[m * FIELDS + 9] == len && nw[m * FIELDS + 11] == t)) m++;
    __local int* o = nw + m * FIELDS;
    if (m < n) {
      const float a = as_float(o[6]);
      o[6] = as_int(fmax(a, bv) + log(1.0f + exp(-fabs(a - bv))));
    } else {
      for (int i = 0; i < ctx; i++) o[i] = !tok ? p[i] : i + 1 < ctx ? p[i + 1] : tok;
      o[6] = as_int(bv); o[7] = (int)h0; o[8] = (int)h1; o[9] = len; o[10] = 1;
      o[11] = t; o[12] = move ? 0 : p[12] + 1; o[13] = bh; o[14] = tok != 0;
      hist[n++] = bh * 65536 + tok;
    }
  }
  for (int i = 0; i < SLOTS * FIELDS; i++) St[i] = nw[i];
  for (int i = 0; i < SLOTS; i++) Hist[step * SLOTS + i] = hist[i];
}
