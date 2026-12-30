#!/usr/bin/env python3
"""TelegramMessenger/TinyASR float32 checkpoint -> model.fp16.bin + model.fp16.idx + tokens.bin + mask.bin (numpy only)

  convert_weights.py <checkpoint dir> <out dir>      e.g. checkpoints/float32/en-es-it-pt weights

model.fp16.idx is text: "cfg <key> <value>" lines from config.json, then "<name> <dtype> <offset> <bytes>" per tensor.
Layouts, all read as they are by kernels/*.cl:
  Linear weights   fp16, [N][K] packed to [K/4][N][4]
  3x3 convs        fp32, packed [Cout/4][Cin][9][4]
  1-D depthwise    fp32, transposed to [taps][C]
  everything else  fp32, unchanged
tokens.bin: u32 count, then u32 length + UTF-8 per piece. mask.bin: one byte per language and token, 1 = allowed
(train.py build_mask_table: the shared ids, English and the language's own block, minus pieces with a letter that
own.json lists only for another language).
"""
import json
import os
import struct
import sys

import numpy as np

SKIP = ("simple_am_proj.", "simple_lm_proj.")  # used in training only


def main():
    src, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    rc, tc = cfg["runtime_config"], cfg["text_config"]
    if cfg["architecture"] != "zipformer":
        sys.exit("only the zipformer checkpoints are supported, this one is " + cfg["architecture"])
    os.makedirs(out, exist_ok=True)

    raw = np.memmap(os.path.join(src, "model.safetensors"), dtype=np.uint8, mode="r")
    hlen = struct.unpack("<Q", raw[:8].tobytes())[0]
    head = json.loads(raw[8 : 8 + hlen].tobytes())
    head.pop("__metadata__", None)

    lines = ["cfg %s %s" % (k, v) for k, v in rc.items()]
    lines.append("cfg langs " + ",".join(tc["lang.%d" % i] for i in range(rc["n_langs"])))
    off = 0
    with open(os.path.join(out, "model.fp16.bin"), "wb") as f:
        for name in sorted(head):
            if name.startswith(SKIP):
                continue
            h = head[name]
            assert h["dtype"] == "F32", name
            a, b = h["data_offsets"]
            t = np.frombuffer(raw[8 + hlen + a : 8 + hlen + b].tobytes(), "<f4").reshape(h["shape"])
            dt = "f32"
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
            elif name.endswith(("causal_conv.weight", "chunkwise_conv.weight")):
                t = t.reshape(t.shape[0], t.shape[-1]).T
            elif name.endswith("chunkwise_conv_scale"):
                t = t.reshape(2, -1, t.shape[-1]).transpose(0, 2, 1)
            d = np.ascontiguousarray(t).tobytes()
            f.write(d)
            lines.append("%s %s %d %d" % (name, dt, off, len(d)))
            off += len(d)
            pad = -off % 64
            f.write(b"\0" * pad)
            off += pad
    open(os.path.join(out, "model.fp16.idx"), "w").write("\n".join(lines) + "\n")

    pieces = json.load(open(os.path.join(src, "tokens.json"), encoding="utf-8"))
    assert len(pieces) == rc["vocab"]
    with open(os.path.join(out, "tokens.bin"), "wb") as f:
        f.write(struct.pack("<I", len(pieces)))
        for p in pieces:
            b = p.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b)
    if os.path.exists(os.path.join(src, "tokenizer", "extra.json")):
        sys.exit("tokenizer/extra.json (merged pieces) is not supported")
    own_path = os.path.join(src, "tokenizer", "own.json")
    own = json.load(open(own_path, encoding="utf-8")) if os.path.exists(own_path) else {}
    langs, shared, size = [tc["lang.%d" % i] for i in range(rc["n_langs"])], rc["shared"], rc["lang_size"]
    mask = np.zeros((len(langs), len(pieces)), np.uint8)
    for i, lang in enumerate(langs):
        mask[i, :shared] = 1
        for r in {"en", lang} & set(langs):
            s = shared + langs.index(r) * size
            mask[i, s : s + size] = 1
        forbid = set("".join("".join(c) for l, c in own.items() if l != lang)) - set(own.get(lang, ""))
        for t in range(shared, len(pieces)):
            if forbid & set(pieces[t]):
                mask[i, t] = 0
    mask.tofile(os.path.join(out, "mask.bin"))
    print("%.1f MB, %d pieces, allowed per language %s" % (off / 1e6, len(pieces), mask.sum(1).tolist()))


if __name__ == "__main__":
    main()
