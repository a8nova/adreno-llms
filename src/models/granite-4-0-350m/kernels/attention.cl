// Reference: model_info/transformers_src/modeling_granitemoehybrid.py:1-90 apply_rotary_pos_emb, rotate_half
// Ported for OpenCL: provides RoPE rotation, GQA attention scores/softmax/out.

#ifdef USE_FP16
  #pragma OPENCL EXTENSION cl_khr_fp16 : enable
  typedef half storage_t;
  #define LOAD(p, i)    vload_half((i), (p))
  #define STORE(p, i, v) vstore_half((v), (i), (p))
#else
  typedef float storage_t;
  #define LOAD(p, i)    ((p)[(i)])
  #define STORE(p, i, v) ((p)[(i)] = (v))
#endif

// Applies RoPE to q/k in-place.
// q layout: [seq_q, num_q_heads, head_dim]
// k layout: [seq_q, num_kv_heads, head_dim]
// cos, sin layout: [seq_total_k, head_dim]
//
// Rotation mixes element d with element d + head_dim/2, so one work-item owns the
// whole pair: it reads both values, then writes both. (One work-item per element
// let a work-item read its partner after another had already rotated it.) A k row
// is shared by num_q_heads/num_kv_heads query heads and is rotated by the first
// of them only, not once per query head.
// Global size: seq_q * num_q_heads * head_dim/2.
__kernel void rope_apply_qk(
    __global storage_t* q,
    __global storage_t* k,
    __global const storage_t* cos,
    __global const storage_t* sin,
    int seq_q,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  int gid = (int)get_global_id(0);
  int half_dim = head_dim / 2;
  if (gid >= seq_q * num_q_heads * half_dim) return;

  int d = gid % half_dim;
  int tmp = gid / half_dim;
  int hq = tmp % num_q_heads;
  int t = tmp / num_q_heads;

  int cs_base = (start_pos + t) * head_dim;
  float c1 = (float)LOAD(cos, cs_base + d),            s1 = (float)LOAD(sin, cs_base + d);
  float c2 = (float)LOAD(cos, cs_base + d + half_dim), s2 = (float)LOAD(sin, cs_base + d + half_dim);

  // HF apply_rotary_pos_emb: x * cos + rotate_half(x) * sin, rotate_half(x) = [-x2, x1]
  int qb = (t * num_q_heads + hq) * head_dim + d;
  float x1 = (float)LOAD(q, qb), x2 = (float)LOAD(q, qb + half_dim);
  STORE(q, qb, x1 * c1 - x2 * s1);
  STORE(q, qb + half_dim, x2 * c2 + x1 * s2);

  int nrep = num_q_heads / num_kv_heads;
  if (hq % nrep == 0) {
    int kb = (t * num_kv_heads + hq / nrep) * head_dim + d;
    x1 = (float)LOAD(k, kb);
    x2 = (float)LOAD(k, kb + half_dim);
    STORE(k, kb, x1 * c1 - x2 * s1);
    STORE(k, kb + half_dim, x2 * c2 + x1 * s2);
  }
}

// Compute attention scores.
// q: [seq_q, q_heads, head_dim]
// k_cache: [seq_k, kv_heads, head_dim]
// scores: [seq_q, q_heads, seq_k]
//
// Reference: model_info/transformers_src/modeling_granitemoehybrid.py eager_attention_forward
//   attn_weights = (query @ key_states.transpose(2,3)) * scaling + attention_mask
//   where key_states = repeat_kv(key, nrep)
//
// IMPORTANT: this kernel is 3D-dispatched from C++ as:
//   gws = {seq_k, q_heads, seq_q}
// so we must read get_global_id(0..2) in that SAME order.
__kernel void gqa_attn_scores(
    __global const storage_t* q,
    __global const storage_t* k_cache,
    __global storage_t* scores,
    int seq_q,
    int seq_k,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scaling) {
  int tk = (int)get_global_id(0);
  int hq = (int)get_global_id(1);
  int tq = (int)get_global_id(2);

  if (tk >= seq_k || hq >= num_q_heads || tq >= seq_q) return;

  int nrep = num_q_heads / num_kv_heads;
  int hk = hq / nrep;

  int q_base = (tq * num_q_heads + hq) * head_dim;
  int k_base = (tk * num_kv_heads + hk) * head_dim;

  float acc = 0.0f;
  for (int d = 0; d < head_dim; d++) {
    acc += (float)LOAD(q, q_base + d) * (float)LOAD(k_cache, k_base + d);
  }

  // Causal mask: this port does cached attention.
  // Query absolute position = start_pos + tq, with start_pos = seq_k - seq_q.
  // So abs_q = (seq_k - seq_q) + tq.
  int abs_q = (seq_k - seq_q) + tq;
  if (tk > abs_q) {
    acc = -INFINITY;
  } else {
    acc *= scaling;
  }

  int out_idx = (tq * num_q_heads + hq) * seq_k + tk;
  STORE(scores, out_idx, acc);
}

// In-place softmax over last dim (seq_k) for each (tq, hq)
__kernel void gqa_softmax(
    __global storage_t* scores,
    int seq_q,
    int seq_k,
    int num_q_heads) {
  int gid = (int)get_global_id(0);
  int total = seq_q * num_q_heads;
  if (gid >= total) return;

  int hq = gid % num_q_heads;
  int tq = gid / num_q_heads;

  int base = (tq * num_q_heads + hq) * seq_k;

  float maxv = -INFINITY;
  for (int i = 0; i < seq_k; i++) {
    float v = (float)LOAD(scores, base + i);
    if (v > maxv) maxv = v;
  }

  float sum = 0.0f;
  for (int i = 0; i < seq_k; i++) {
    float e = exp((float)LOAD(scores, base + i) - maxv);
    sum += e;
    STORE(scores, base + i, e);
  }

  float inv = 1.0f / sum;
  for (int i = 0; i < seq_k; i++) {
    float p = (float)LOAD(scores, base + i) * inv;
    STORE(scores, base + i, p);
  }
}

// Compute attn output.
// probs: [seq_q, q_heads, seq_k]
// v_cache: [seq_k, kv_heads, head_dim]
// out: [seq_q, q_heads, head_dim]
//
// IMPORTANT: this kernel is 3D-dispatched from C++ as:
//   gws = {head_dim, q_heads, seq_q}
// so gid0=head_dim index, gid1=head, gid2=time.
__kernel void gqa_attn_out(
    __global const storage_t* probs,
    __global const storage_t* v_cache,
    __global storage_t* out,
    int seq_q,
    int seq_k,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  int d = (int)get_global_id(0);
  int hq = (int)get_global_id(1);
  int tq = (int)get_global_id(2);

  if (d >= head_dim || hq >= num_q_heads || tq >= seq_q) return;

  int nrep = num_q_heads / num_kv_heads;
  int hv = hq / nrep;

  float acc = 0.0f;
  int p_base = (tq * num_q_heads + hq) * seq_k;
  int v_head_base = hv * head_dim;
  for (int tk = 0; tk < seq_k; tk++) {
    float p = (float)LOAD(probs, p_base + tk);
    int v_idx = (tk * num_kv_heads + hv) * head_dim + d;
    acc += p * (float)LOAD(v_cache, v_idx);
  }

  int out_idx = (tq * num_q_heads + hq) * head_dim + d;
  STORE(out, out_idx, acc);
}
