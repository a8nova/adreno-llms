#!/usr/bin/env python3
"""TelegramMessenger/TinyASR float32 checkpoint -> model.fp16.bin + model.fp16.idx + tokens.bin + mask.bin (numpy only)

  convert_weights.py <checkpoint dir> <out dir>      e.g. checkpoints/float32/en-es-it-pt weights

model.fp16.idx is text: "cfg <key> <value>" lines from config.json, then "<name> <dtype> <offset> <bytes>" per tensor.
Layouts, all read as they are by kernels/*.cl:
  Linear weights   fp16, [N][K] packed to [K/4][N][4]
  3x3 convs        fp32, packed [Cout/4][Cin][9][4]
  1-D depthwise    fp32, transposed to [taps][C]
  everything else  fp32, unchanged
Matrices that always run one after the other are joined here, so the phone has fewer products to make:
  decoder.lstm            the four gates over [embedding, h]: [weight_ih | weight_hh], bias_ih + bias_hh
  joiner.decoder_proj     over [decoder conv, h]: [W | W * gate * lstm_proj]
                          packs with a second decoder conv: [W | W * gate * conv2_out]
  joiner.output_linear    one row per token, then one per duration (filled up to a multiple of 4)
  lang_dec.bias           per language: the bias of joiner.decoder_proj + W * the language's decoder vector
tokens.bin: u32 count, then u32 length + UTF-8 per piece. mask.bin: one byte per language and token, 1 = allowed
(train.py build_mask_table: the shared ids, English and the language's own block, minus pieces with a letter that
config.json lists as another language's own; tokenizer/own.json is not used, its lists are not always this pack's).
"""
import json
import os
import struct
import sys

import numpy as np

SKIP = ("simple_am_proj.", "simple_lm_proj.")  # used in training only
SPECIAL = 32  # blank, punctuation and reserved ids at the start of every vocabulary


def read_checkpoint(src):
    path = next(p for p in (os.path.join(src, n) for n in ("model.safetensors", "model.dequantized.safetensors")) if os.path.exists(p))
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    hlen = struct.unpack("<Q", raw[:8].tobytes())[0]
    head = json.loads(raw[8 : 8 + hlen].tobytes())
    head.pop("__metadata__", None)
    t = {}
    for name, h in head.items():
        if name.startswith(SKIP):
            continue
        assert h["dtype"] == "F32", name
        a, b = h["data_offsets"]
        t[name] = np.frombuffer(raw[8 + hlen + a : 8 + hlen + b], "<f4").reshape(h["shape"])
    return t


def join_decoder(t, n_langs):
    """The merges above; returns the extra config values."""
    cfg = {}
    W, b = t["joiner.decoder_proj.weight"], t["joiner.decoder_proj.bias"]
    if "lang_dec.weight" in t:
        t["lang_dec.bias"] = b + t.pop("lang_dec.weight")[:n_langs] @ W.T
    if "decoder.lstm_proj.weight" in t:
        cfg["lstm"] = 1
        proj = t.pop("decoder.lstm_proj.weight") * t.pop("decoder.lstm_gate_m.g").reshape(())
        t["joiner.decoder_proj.weight"] = np.concatenate([W, W @ proj], 1)
        p = "decoder.lstm."
        t[p + "weight"] = np.concatenate([t.pop(p + "weight_ih_l0"), t.pop(p + "weight_hh_l0")], 1)
        t[p + "bias"] = t.pop(p + "bias_ih_l0") + t.pop(p + "bias_hh_l0")
    if "decoder.conv2_out.weight" in t:
        out = t.pop("decoder.conv2_out.weight") * t.pop("decoder.conv2_gate.g").reshape(())
        t["joiner.decoder_proj.weight"] = np.concatenate([W, W @ out], 1)
    if "joiner.duration_linear.weight" in t:
        dw, db = t.pop("joiner.duration_linear.weight"), t.pop("joiner.duration_linear.bias")
        n = cfg["durations"] = len(db)
        pad = -n % 4
        o = "joiner.output_linear."
        t[o + "weight"] = np.concatenate([t[o + "weight"], dw, np.zeros((pad, dw.shape[1]), "<f4")])
        t[o + "bias"] = np.concatenate([t[o + "bias"], db, np.zeros(pad, "<f4")])
    return cfg


def fold_zapformer(t, rc):
    """Zapformer: constant factors go into the weights, scalars into small ".host" tensors that the CPU reads."""
    t["encoder_embed.out.weight"] = t["encoder_embed.out.weight"] * np.float32(0.15)
    t["encoder_embed.out.bias"] = t["encoder_embed.out.bias"] * np.float32(0.15)

    def pop(*names):
        return np.concatenate([t.pop(n).reshape(-1) for n in names])

    t["encoder.out_norm.host"] = pop("encoder.out_norm.scale", "encoder.out_norm.eps")
    for s in range(rc["n_stacks"]):
        e = "encoder.encoders.%d." % s
        w = t[e + "proj.weight"]
        t[e + "proj.weight"] = w * np.float32(w.shape[1] ** -0.5 / 0.3)  # OrthogonalLinear.weight_scale
        t[e + "scales.host"] = pop(e + "input_scale", e + "residual_scales")
        qd, heads = rc["query_head_dim.%d" % s], rc["num_heads.%d" % s]
        for l in range(rc["num_encoder_layers.%d" % s]):
            p = e + "layers.%d." % l
            norms = [p + "self_attn.in_norm." + n for n in ("scale", "eps")]
            norms += [p + "norm." + n for n in ("scale", "offset", "ballast_rms", "ballast_frames")]
            t[p + "scales.host"] = pop(*norms)
            for n in ("weight", "bias"):  # the keys, times query_head_dim^-0.5
                k = t[p + "self_attn.qkp_in_proj." + n] = t[p + "self_attn.qkp_in_proj." + n].copy()
                k[heads * qd : 2 * heads * qd] *= np.float32(qd**-0.5)
            r = p + "self_attn.rel_pos.weight"
            t[r] = t[r].reshape(-1, t[r].shape[-1])
            if rc["cnn_module_kernel.%d" % s]:
                t[p + "conv_module.in_proj.weight"] = t[p + "conv_module.in_proj.weight"] * np.float32(3)


def drop_block(t, rc, langs):
    """The uz checkpoint was trained with a second language (Russian) that the author leaves out of the runtime model
    (support/export_tzf2.py DROP_LANGS): its token block and its language vectors go, the ones after it move up."""
    shared, size = SPECIAL, rc["lang_size"]
    assert langs[0] == "en" and langs[1] == "uz-Latn", langs
    rows = t["decoder.embedding.weight"].shape[0]
    for k in ("decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias"):
        assert t[k].shape[0] == rows
        t[k] = np.delete(t[k], np.s_[shared + size : shared + 2 * size], 0)
    for k in ("lang_embed.weight", "lang_dec.weight"):
        if k in t:
            t[k] = np.delete(t[k], 1, 0)


def token_table(src, rc, rows):
    """The pieces of the checkpoint's rows. config.json's vocabulary can have empty blocks that the checkpoint left out."""
    pieces = json.load(open(os.path.join(src, "tokens.json"), encoding="utf-8"))
    if len(pieces) != rows:
        pieces = pieces[:SPECIAL] + [p for p in pieces[SPECIAL:] if p != "<unused>"]
    assert len(pieces) == rows, "%d pieces for %d rows" % (len(pieces), rows)
    return pieces


def mask_table(rc, tc, langs, pieces):
    shared, size = SPECIAL, rc["lang_size"] or len(pieces) - SPECIAL  # lang_size 0: all languages share one block
    blocks = (len(pieces) - shared) // size
    own = {i: tc.get("lang.%d.own" % i, "") for i in range(len(langs))}
    mask = np.zeros((len(langs), len(pieces)), np.uint8)
    for i in range(len(langs)):
        mask[i, :shared] = 1
        for b in {i if blocks > 1 else 0} | ({langs.index("en")} if "en" in langs else set()):
            mask[i, shared + b * size : shared + (b + 1) * size] = 1
        forbid = set("".join(c for l, c in own.items() if l != i)) - set(own[i])
        for t in range(shared, len(pieces)):
            if forbid & set(pieces[t]):
                mask[i, t] = 0
    return mask


def main():
    src, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    rc, tc = cfg["runtime_config"], cfg["text_config"]
    if cfg["architecture"] not in ("zipformer", "zapformer"):
        sys.exit("unknown architecture " + cfg["architecture"])
    if os.path.exists(os.path.join(src, "tokenizer", "extra.json")):
        sys.exit("tokenizer/extra.json (merged pieces) is not supported")
    os.makedirs(out, exist_ok=True)

    tensors = read_checkpoint(src)
    langs = [tc["lang.%d" % i] for i in range(rc["n_langs"])]
    if rc["lang_size"] and tensors["decoder.embedding.weight"].shape[0] == rc.get("vocab", 0) + rc["lang_size"]:
        drop_block(tensors, rc, langs)
    rows = tensors["decoder.embedding.weight"].shape[0]
    if cfg["architecture"] == "zapformer":
        fold_zapformer(tensors, rc)
    extra = join_decoder(tensors, len(langs))
    lines = ["cfg %s %s" % (k, v) for k, v in {**rc, "vocab": rows, **extra}.items()]
    lines.append("cfg langs " + ",".join(langs))
    off = 0
    with open(os.path.join(out, "model.fp16.bin"), "wb") as f:
        for name in sorted(tensors):
            t, dt = tensors[name], "f32"
            linear = t.ndim == 2 and name.endswith(".weight") and "embed" not in name.split(".")[-2]
            if "pointwise_conv" in name and name.endswith(".weight"):
                t, linear = t.reshape(t.shape[0], t.shape[1]), True
            if name == "encoder_embed.out.weight":
                linear = True
            if linear:
                n, k = t.shape
                assert n % 4 == 0 and k % 4 == 0, (name, t.shape)
                t, dt = t.astype("<f2").reshape(n, k // 4, 4).transpose(1, 0, 2), "f16"
                assert np.isfinite(t).all(), name
            elif name.startswith("encoder_embed.conv.") and t.ndim == 4:
                co, ci, kh, kw = t.shape
                assert (kh, kw) == (3, 3) and co % 4 == 0
                t = t.reshape(co // 4, 4, ci, 9).transpose(0, 2, 3, 1)
            elif name.endswith(("causal_conv.weight", "chunkwise_conv.weight", "conv_module.depthwise_conv.weight", "conv2_dw.weight")):
                t = t.reshape(t.shape[0], t.shape[-1]).T
            elif name.endswith("chunkwise_conv_scale"):
                t = t.reshape(2, -1, t.shape[-1]).transpose(0, 2, 1)
            d = np.ascontiguousarray(t, t.dtype).tobytes()
            f.write(d)
            lines.append("%s %s %d %d" % (name, dt, off, len(d)))
            off += len(d)
            pad = -off % 64
            f.write(b"\0" * pad)
            off += pad
    open(os.path.join(out, "model.fp16.idx"), "w").write("\n".join(lines) + "\n")

    pieces = token_table(src, rc, rows)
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
