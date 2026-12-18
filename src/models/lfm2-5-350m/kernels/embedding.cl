// Reference: model_info/transformers_src/modeling_lfm2.py:320-377 Lfm2Model.forward (embed_tokens) and typical embedding lookup
// Note: This port uses a simple embedding gather. LFM2 uses RoPE for attention; there is NO learned position embedding.

#include "utils.cl"

// input_ids: int32[seq]
// embed: storage_t[vocab, hidden]
// out: storage_t[seq, hidden]
__kernel void embedding_forward(
    __global const int* input_ids,
    __global const storage_t* embed,
    __global storage_t* out,
    const int seq_len,
    const int hidden_size) {
  // One work-item per output element (was one work-item per token looping over all
  // hidden_size elements serially: ~0.23 ms per decode token on a Mali-G57).
  const int gid = get_global_id(0);
  if (gid >= seq_len * hidden_size) return;
  const int t = gid / hidden_size;
  const int d = gid - t * hidden_size;
  const int token_id = input_ids[t];
  if (token_id < 0) return;
  const float v = LOAD(embed, token_id * hidden_size + d);
  STORE(out, t * hidden_size + d, v);
}
