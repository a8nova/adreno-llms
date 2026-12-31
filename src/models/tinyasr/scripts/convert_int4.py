#!/usr/bin/env python3
"""TelegramMessenger/TinyASR models/<pack>.tzf.gz -> model.int4.bin + model.int4.idx + tokens.bin + mask.bin (numpy only)

  convert_int4.py <pack.tzf.gz> <out dir>

The .tzf.gz holds the author's own weights, trained for 4 bits, and everything else the engine needs. Nothing is
quantized again. The 5 rows that score the durations are fp32 in the zapformer packs; to stay part of the 8-bit output
layer they become the sum of two 8-bit rows (duration_parts 2: a row and 256 times what it leaves over). Same files as
convert_weights.py, with these dtypes:
  q4    uint [K/8][N], 8 columns of 4 bits, two's complement     + "<name>.scale", f16 [ceil(K/64)][N]
  q8    int8 [K/4][N/4][4 columns][4 rows]                       + "<name>.scale", f16 [ceil(K/64)][N]
  f16   a matrix in fp16, [K/4][N][4]: joiner.decoder_proj, which is joined from two, and the zapformer stacks' proj
  h32   small tensors, fp16 in the file and fp32 on the GPU
decoder.embedding is int8 [tokens][512] with one scale per token.
"""
import gzip
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from convert_weights import SPECIAL, mask_table

GROUP = 64


class Quant:
    """Whole numbers [N][K] times one scale per row and GROUP columns."""

    def __init__(self, codes, scales, bits):
        self.codes, self.scales, self.bits, self.shape, self.ndim = codes, scales, bits, codes.shape, 2

    def dense(self):
        return self.codes * np.repeat(self.scales, GROUP, 1)[:, : self.shape[1]]

    def rows(self, keep):
        return Quant(self.codes[keep], self.scales[keep], self.bits)

    def times(self, factor, rows=slice(None)):
        s = self.scales.copy()
        s[rows] *= np.float32(factor)
        return Quant(self.codes, s, self.bits)


def read_tzf(path):
    data = gzip.open(path, "rb").read()
    pos = 0

    def take(n):
        nonlocal pos
        if n < 0 or pos + n > len(data):
            raise ValueError("the file is cut off")
        pos += n
        return data[pos - n : pos]

    def num(f):
        return struct.unpack("<" + f, take(struct.calcsize("<" + f)))[0]

    def text():
        return take(num("H")).decode("utf-8")

    def align():
        take(-pos % 4)

    if take(4) not in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
        raise ValueError("not a TZF model")
    rc = {}
    for _ in range(num("I")):
        k = text()
        rc[k] = num("i")
    tc = {}
    for _ in range(num("I")):
        k = text()
        tc[k] = text()
    t = {}
    for _ in range(num("I")):
        name = text()
        kind, nd = num("B"), num("B")
        shape = [num("I") for _ in range(nd)]
        if kind == 0:
            align()
            t[name] = np.frombuffer(take(4 * math.prod(shape)), "<f4").reshape(shape)
            continue
        bits, group, half_scale = num("B"), num("I"), num("B")
        rows, cols = shape[0], math.prod(shape[1:])
        padded = -(-cols // group) * group
        assert kind == 1 and bits in (4, 8) and rows * padded * bits % 8 == 0, name
        align()
        raw = np.frombuffer(take(rows * padded * bits // 8), np.uint8)
        align()
        dt = "<f2" if half_scale else "<f4"
        scales = np.frombuffer(take(rows * padded // group * int(dt[2])), dt).astype("<f4").reshape(rows, -1)
        codes = raw.view(np.int8) if bits == 8 else np.stack([raw & 15, raw >> 4], 1).reshape(-1).astype(np.int8) - 8
        codes = codes.reshape(rows, padded)[:, :cols]
        matrix = nd == 2 or name.startswith("encoder_embed.convnext.pointwise")
        if matrix and (group % GROUP == 0 or group >= cols):
            t[name] = Quant(codes, scales[:, np.arange(-(-cols // GROUP)) * GROUP // group], bits)
        else:
            t[name] = (codes * np.repeat(scales, group, 1)[:, :cols]).reshape(shape)
    pieces = [text() for _ in range(num("I"))]
    assert pos == len(data)
    return rc, tc, t, pieces


def dense(a):
    return a.dense() if isinstance(a, Quant) else a


def quant8(a):
    n, k = a.shape
    parts = np.pad(a, ((0, 0), (0, -k % GROUP))).reshape(n, -1, GROUP)
    s = (np.maximum(np.abs(parts).max(2), 1e-3) / 127).astype("<f2").astype("<f4")
    return Quant(np.clip(np.rint(parts / s[:, :, None]), -127, 127).astype(np.int8).reshape(n, -1)[:, :k], s, 8)


def stack(parts):
    parts = [p if isinstance(p, Quant) else quant8(p) for p in parts]
    return Quant(np.concatenate([p.codes for p in parts]), np.concatenate([p.scales for p in parts]), 8)


def drop_unused(t, rc, pieces):
    """Token blocks of languages that are not in this pack are full of <unused> pieces."""
    size = rc["lang_size"] or len(pieces) - SPECIAL
    keep = list(range(SPECIAL))
    for a in range(SPECIAL, len(pieces), size):
        if set(pieces[a : a + size]) != {"<unused>"}:
            keep += range(a, a + size)
    if len(keep) < len(pieces):
        for k in ("decoder.embedding.weight", "joiner.output_linear.weight"):
            t[k] = t[k].rows(keep)
        t["joiner.output_linear.bias"] = t["joiner.output_linear.bias"][keep]
    return [pieces[i] for i in keep]


def join_decoder(t, n_langs):
    """The merges of convert_weights.py."""
    cfg, second = {}, None
    W, b = dense(t["joiner.decoder_proj.weight"]), t["joiner.decoder_proj.bias"]
    if "lang_dec.weight" in t:
        t["lang_dec.bias"] = b + dense(t.pop("lang_dec.weight"))[:n_langs] @ W.T
    if "decoder.lstm_proj.weight" in t:
        cfg["lstm"] = 1
        second = dense(t.pop("decoder.lstm_proj.weight")) * t.pop("decoder.lstm_gate_m.g").reshape(())
        p = "decoder.lstm."
        x, h = t.pop(p + "weight_ih_l0"), t.pop(p + "weight_hh_l0")
        assert x.bits == h.bits == 8 and x.shape[1] % GROUP == 0
        t[p + "weight"] = Quant(np.concatenate([x.codes, h.codes], 1), np.concatenate([x.scales, h.scales], 1), 8)
        t[p + "bias"] = t.pop(p + "bias_ih_l0") + t.pop(p + "bias_hh_l0")
    if "decoder.conv2_out.weight" in t:
        second = dense(t.pop("decoder.conv2_out.weight")) * t.pop("decoder.conv2_gate.g").reshape(())
    if second is not None:
        t["joiner.decoder_proj.weight"] = np.concatenate([W, W @ second], 1)
    if "joiner.duration_linear.weight" in t:
        dw, db = t.pop("joiner.duration_linear.weight"), t.pop("joiner.duration_linear.bias")
        cfg["durations"] = len(db)
        parts = [dw]
        if not isinstance(dw, Quant):
            parts = [quant8(dw)]
            parts.append(quant8((dw - parts[0].dense()) * 256))
            cfg["duration_parts"] = 2
        pad = -len(db) * len(parts) % 4
        o = "joiner.output_linear."
        t[o + "weight"] = stack([t[o + "weight"], *parts, np.zeros((pad, dw.shape[1]), "<f4")])
        t[o + "bias"] = np.concatenate([t[o + "bias"], db, np.zeros(len(db) * (len(parts) - 1) + pad, "<f4")])
    return cfg


def fold_zapformer(t, rc):
    """As in convert_weights.py; the scale of the stacks' proj is already in the author's file."""

    def times(name, factor, rows=slice(None)):
        a = t[name]
        if isinstance(a, Quant):
            t[name] = a.times(factor, rows)
        else:
            t[name] = a.copy()
            t[name][rows] *= np.float32(factor)

    def pop(*names):
        return np.concatenate([t.pop(n).reshape(-1) for n in names])

    times("encoder_embed.out.weight", 0.15)
    times("encoder_embed.out.bias", 0.15)
    t["encoder.out_norm.host"] = pop("encoder.out_norm.scale", "encoder.out_norm.eps")
    for s in range(rc["n_stacks"]):
        e = "encoder.encoders.%d." % s
        t[e + "scales.host"] = pop(e + "input_scale", e + "residual_scales")
        qd, heads = rc["query_head_dim.%d" % s], rc["num_heads.%d" % s]
        for l in range(rc["num_encoder_layers.%d" % s]):
            p = e + "layers.%d." % l
            norms = [p + "self_attn.in_norm." + n for n in ("scale", "eps")]
            norms += [p + "norm." + n for n in ("scale", "offset", "ballast_rms", "ballast_frames")]
            t[p + "scales.host"] = pop(*norms)
            for n in ("weight", "bias"):  # the keys
                times(p + "self_attn.qkp_in_proj." + n, qd**-0.5, np.s_[heads * qd : 2 * heads * qd])
            r = p + "self_attn.rel_pos.weight"
            t[r] = dense(t[r]).reshape(-1, t[r].shape[-1])
            if rc["cnn_module_kernel.%d" % s]:
                times(p + "conv_module.in_proj.weight", 3)


def half(a):
    h = np.asarray(a).astype("<f2")
    assert np.isfinite(h).all()
    return h


def pack(name, a):
    """[(name, dtype, array)] as the engine reads it"""
    if name == "decoder.embedding.weight":
        assert a.bits == 8 and (a.scales == a.scales[:, :1]).all()
        return [(name, "q8", a.codes), (name + ".scale", "f16", half(a.scales[:, 0]))]
    if name == "lang_embed.weight":
        return [(name, "h32", half(dense(a)))]
    if isinstance(a, Quant):
        n, k = a.shape
        assert n % 4 == 0 and k % (32 // a.bits) == 0, (name, a.shape)
        if a.bits == 4:
            c = (a.codes.astype(np.int32) & 15).astype("<u4").reshape(n, k // 8, 8)
            c = (c << (np.arange(8, dtype="<u4") * 4)).sum(2, dtype="<u4").T
        else:
            c = a.codes.reshape(n // 4, 4, k // 4, 4).transpose(2, 0, 3, 1)
        return [(name, "q%d" % a.bits, c), (name + ".scale", "f16", half(a.scales.T))]
    if name.endswith((".host", "bias")) or "log_scale" in name or "downsample" in name:
        return [(name, "f32", a)]
    if "pointwise_conv" in name:
        a = a.reshape(a.shape[:2])
    if a.ndim == 2 and name.endswith(".weight"):
        n, k = a.shape
        assert n % 4 == 0 and k % 4 == 0, (name, a.shape)
        return [(name, "f16", half(a).reshape(n, k // 4, 4).transpose(1, 0, 2))]
    if name.startswith("encoder_embed.conv."):
        co, ci, kh, kw = a.shape
        assert (kh, kw) == (3, 3) and co % 4 == 0
        a = a.reshape(co // 4, 4, ci, 9).transpose(0, 2, 3, 1)
    elif name.endswith(("causal_conv.weight", "chunkwise_conv.weight", "conv_module.depthwise_conv.weight", "conv2_dw.weight")):
        a = a.reshape(a.shape[0], a.shape[-1]).T
    elif name.endswith("chunkwise_conv_scale"):
        a = a.reshape(2, -1, a.shape[-1]).transpose(0, 2, 1)
    return [(name, "h32", half(a))]


def main():
    src, out = sys.argv[1], sys.argv[2]
    rc, tc, t, pieces = read_tzf(src)
    os.makedirs(out, exist_ok=True)
    t = {k: v for k, v in t.items() if not k.startswith("eou_head.")}  # the end-of-speech detector is not used
    langs = [tc["lang.%d" % i] for i in range(rc["n_langs"])]
    pieces = drop_unused(t, rc, pieces)
    if rc.get("arch"):
        fold_zapformer(t, rc)
    extra = join_decoder(t, len(langs))
    lines = ["cfg %s %s" % (k, v) for k, v in {**rc, "vocab": len(pieces), **extra}.items()]
    lines.append("cfg langs " + ",".join(langs))
    off = 0
    with open(os.path.join(out, "model.int4.bin"), "wb") as f:
        for name in sorted(t):
            for n, dt, a in pack(name, t[name]):
                d = np.ascontiguousarray(a).tobytes()
                f.write(d)
                lines.append("%s %s %d %d" % (n, dt, off, len(d)))
                off += len(d)
                pad = -off % 64
                f.write(b"\0" * pad)
                off += pad
    with open(os.path.join(out, "model.int4.idx"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "tokens.bin"), "wb") as f:
        f.write(struct.pack("<I", len(pieces)))
        for p in pieces:
            b = p.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b)
    mask = mask_table(rc, tc, langs, pieces)
    mask.tofile(os.path.join(out, "mask.bin"))
    print("%.1f MB, %d pieces, allowed per language %s" % (off / 1e6, len(pieces), mask.sum(1).tolist()))


if __name__ == "__main__":
    main()
