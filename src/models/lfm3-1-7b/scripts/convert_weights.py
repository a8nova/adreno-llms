#!/usr/bin/env python3
"""LiquidAI/LFM3-1.7B-GGUF  LFM3-1.7B-QAD-Q4_0.gguf  ->  model.q4.bin + model.q4.idx   (numpy only)

Layout change only, no requantization:
  Q4_0 tensors (every projection): the 16 nibble bytes of each 32-weight block go to `<name>`   [N][K/32][16]
      and the block's fp16 scale to `<name>.s` [N][K/32]. weight = (nibble - 8) * scale; byte j holds
      weight j in its low nibble and weight j + 16 in its high nibble (ggml's own order).
  Q6_K token embedding (also the output layer): unpacked to int8 [N][K] and fp16 scale [N][K/16].
      weight = q * scale, q in -32..31, the exact Q6_K values.
  F32 norms and conv weights: unchanged.
Matrices fed by the same input are stacked, so one GPU dispatch covers them: q|k|v|gate, and gate|up of the MLP.

usage: convert_weights.py MODEL.gguf OUT_DIR [tokenizer.txt to check the vocabulary against]
"""
import os
import struct
import sys

import numpy as np

ALIGN = 256
T_F32, T_Q4_0, T_Q6_K = 0, 2, 14


class Gguf:
    def __init__(self, path):
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.p = 0
        if self.raw(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        _, nt, nk = self.rd("IQQ")
        self.kv = {}
        for _ in range(nk):
            k = self.s()
            self.kv[k] = self.val(self.rd("I")[0])
        self.t = {}
        for _ in range(nt):
            n = self.s()
            nd, = self.rd("I")
            dims = self.rd("Q" * nd)
            ty, off = self.rd("IQ")
            self.t[n] = (dims, ty, off)
        a = self.kv.get("general.alignment", 32)
        self.base = (self.p + a - 1) // a * a
        self.used = set()

    def raw(self, n):
        b = self.mm[self.p:self.p + n].tobytes()
        self.p += n
        return b

    def rd(self, f):
        f = "<" + f
        return struct.unpack(f, self.raw(struct.calcsize(f)))

    def s(self):
        return self.raw(self.rd("Q")[0]).decode("utf-8", "replace")

    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.rd("IQ")
            return [self.val(et) for _ in range(n)]
        return self.rd({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])[0]

    def data(self, name, want, nbytes):
        self.used.add(name)
        dims, ty, off = self.t[name]
        if ty != want:
            raise SystemExit(f"{name}: type {ty}, expected {want}")
        return self.mm[self.base + off:self.base + off + nbytes]

    def f32(self, name):
        dims = self.t[name][0]
        return self.data(name, T_F32, 4 * int(np.prod(dims))).view(np.float32).reshape(dims[::-1])

    def q4(self, name):
        K, N = self.t[name][0]
        b = self.data(name, T_Q4_0, N * K // 32 * 18).reshape(N, K // 32, 18)
        return b[:, :, 2:], b[:, :, :2].copy().view(np.float16)[:, :, 0]

    def q6(self, name):
        """Q6_K super-block of 256: 128 B low nibbles, 64 B high bit pairs, 16 int8 scales, fp16 d."""
        K, N = self.t[name][0]
        b = self.data(name, T_Q6_K, N * K // 256 * 210).reshape(-1, 210)
        ql, qh = b[:, :128].reshape(-1, 2, 64), b[:, 128:192].reshape(-1, 2, 32)
        sc = b[:, 192:208].copy().view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view(np.float16).astype(np.float32)
        lo = np.concatenate([ql & 15, ql >> 4], axis=2)                       # per 128: 32,32 | 32,32
        hi = np.concatenate([(qh >> s) & 3 for s in (0, 2, 4, 6)], axis=2)
        q = (lo | (hi << 4)).astype(np.int16) - 32
        return q.astype(np.int8).reshape(N, K), (sc * d).astype(np.float16).reshape(N, K // 16)


class Blob:
    def __init__(self, d):
        self.f = open(os.path.join(d, "model.q4.bin"), "wb")
        self.i = open(os.path.join(d, "model.q4.idx"), "w")
        self.off = 0

    def add(self, name, dt, arr):
        b = np.ascontiguousarray(arr).tobytes()
        pad = -self.off % ALIGN
        self.f.write(b"\0" * pad)
        self.off += pad
        self.i.write(f"{name} {dt} {self.off} {len(b)}\n")
        self.f.write(b)
        self.off += len(b)


def main():
    g = Gguf(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    kv = g.kv
    A = "lfm3."
    want = {"block_count": 24, "embedding_length": 2048, "feed_forward_length": 7680, "attention.head_count": 16,
            "attention.sliding_window": 256, "shortconv.l_cache": 7, "attention.key_length": 128}
    for k, v in want.items():
        if kv[A + k] != v:
            raise SystemExit(f"{k} = {kv[A + k]}, the engine is built for {v}")
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as f:
            n = int(f.readline().split()[1])
            ids = [int(f.readline().split()[0]) for _ in range(n)]
        print(f"tokenizer: {n} entries, max id {max(ids)}; gguf vocabulary {len(kv['tokenizer.ggml.tokens'])}")
    b = Blob(out)

    def q4(name, *src):
        parts = [g.q4(s) for s in src]
        b.add(name, "q4", np.concatenate([p[0] for p in parts]))
        b.add(name + ".s", "f16", np.concatenate([p[1] for p in parts]))

    q, s = g.q6("token_embd.weight")
    b.add("embed", "i8", q)
    b.add("embed.s", "f16", s)
    b.add("final_norm", "f32", g.f32("output_norm.weight"))
    kvh, swa = kv[A + "attention.head_count_kv"], kv[A + "attention.sliding_window_pattern"]
    types = []
    for i in range(24):
        p, L = f"blk.{i}.", f"L{i}."
        b.add(L + "operator_norm", "f32", g.f32(p + "attn_norm.weight"))
        b.add(L + "post_operator_norm", "f32", g.f32(p + "post_attention_norm.weight"))
        b.add(L + "ffn_norm", "f32", g.f32(p + "ffn_norm.weight"))
        b.add(L + "post_ffn_norm", "f32", g.f32(p + "post_ffw_norm.weight"))
        if kvh[i] == 0:
            types.append(0)
            q4(L + "in_proj", p + "shortconv.in_proj.weight")
            q4(L + "out_proj", p + "shortconv.out_proj.weight")
            b.add(L + "conv_w", "f32", g.f32(p + "shortconv.conv.weight"))
        else:
            types.append(2 if swa[i] else 1)
            q4(L + "qkvg", *[p + f"attn_{x}.weight" for x in ("q", "k", "v", "gate")])
            q4(L + "o_proj", p + "attn_output.weight")
            b.add(L + "q_norm", "f32", g.f32(p + "attn_q_norm.weight"))
            b.add(L + "k_norm", "f32", g.f32(p + "attn_k_norm.weight"))
        q4(L + "w13", p + "ffn_gate.weight", p + "ffn_up.weight")
        q4(L + "w2", p + "ffn_down.weight")
    if types != [0, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0]:   # LT in engine.h
        raise SystemExit(f"layer types {types} are not the ones the engine is built for")
    r = g.f32("rope_freqs.weight")
    print("rope_freqs:", r[:3], "...", r[-3:], "(1 = rotated, huge = not)")
    left = set(g.t) - g.used
    if left:
        raise SystemExit(f"unused tensors: {sorted(left)[:8]}")
    print(f"wrote {b.off / 1e6:.0f} MB")


main()
