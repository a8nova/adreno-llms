#!/usr/bin/env python3
"""
Numpy ground truth for the Bonsai-27B vision tower.

This is the oracle the device implementation is diffed against. It exists for the same reason the
text port used llama.cpp's eval-callback: a re-reading of my own C++ is not independent evidence.
Every op here is transcribed from
transformers/models/qwen3_vl/modeling_qwen3_vl.py (Qwen3VLVisionModel).

  ./scripts/vision_reference.py <vision.nnb> <image> <out.bin>
  ./scripts/compare_vision.py <device.bin> <reference.bin>
"""
import json
import struct
import sys

import numpy as np
from PIL import Image


def load_nnb(path):
    f = open(path, 'rb')
    if f.read(8) != b'NNBVIS\x00\x00':
        sys.exit('not a vision .nnb')
    (hl,) = struct.unpack('<Q', f.read(8))
    hdr = json.loads(f.read(hl))
    base = f.tell()
    mm = np.memmap(path, dtype=np.uint8, mode='r')

    def get(name):
        s = hdr['tensors'][name]
        raw = mm[base + s['offset']: base + s['offset'] + s['nbytes']]
        ne = 1
        for d in s['dims']:
            ne *= d
        if s['kind'] == 'f32':
            v = raw.view(np.float32)[:ne]
        elif s['kind'] == 'f16':
            v = raw.view(np.float16)[:ne].astype(np.float32)
        elif s['kind'] == 'q8_0':
            # 32 values per block: [fp16 scale][32 x int8]
            b = raw[:(ne // 32) * 34].reshape(-1, 34)
            scale = b[:, :2].copy().view(np.float16).astype(np.float32)
            q = b[:, 2:].view(np.int8).astype(np.float32)
            v = (scale * q).reshape(-1)
        else:
            sys.exit(f'unknown kind {s["kind"]}')
        return np.array(v, dtype=np.float32), s['dims']

    return hdr['meta'], get


def smart_resize(h, w, factor=32, min_px=56 * 56, max_px=1003520):
    def rnd(v):
        return max(factor, int(round(v / factor) * factor))
    hb, wb = rnd(h), rnd(w)
    if hb * wb > max_px:
        beta = ((h * w) / max_px) ** 0.5
        hb = max(factor, int(np.floor(h / beta / factor) * factor))
        wb = max(factor, int(np.floor(w / beta / factor) * factor))
    elif hb * wb < min_px:
        beta = (min_px / (h * w)) ** 0.5
        hb = int(np.ceil(h * beta / factor) * factor)
        wb = int(np.ceil(w * beta / factor) * factor)
    return hb, wb


def layer_norm(x, g, b, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def main():
    nnb_path, img_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    meta, get = load_nnb(nnb_path)
    H, FF, NH = 1152, 4304, 16
    HD, P, G, DEPTH, OUT = H // NH, 16, 2, 27, 5120

    im = Image.open(img_path).convert('RGB')
    W0, H0 = im.size
    rh, rw = smart_resize(H0, W0, P * G)
    im = im.resize((rw, rh), Image.BICUBIC)
    # mean == std == 0.5 for this model (NOT CLIP's constants)
    px = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5      # [rh, rw, 3]

    prows, pcols = rh // P, rw // P
    # Merge-block order: consecutive groups of G*G patches form one 2x2 neighbourhood, and the
    # feature vector is [channel][py][px]. Matches transpose(0,3,6,4,7,2,1,5,8) in the processor.
    patches = np.zeros((prows * pcols, 3 * P * P), dtype=np.float32)
    i = 0
    for by in range(prows // G):
        for bx in range(pcols // G):
            for sy in range(G):
                for sx in range(G):
                    y0, x0 = (by * G + sy) * P, (bx * G + sx) * P
                    blk = px[y0:y0 + P, x0:x0 + P, :]                # [P,P,3]
                    patches[i] = blk.transpose(2, 0, 1).reshape(-1)  # [3,P,P] -> flat
                    i += 1
    M = i

    pw0, _ = get('v.patch_embd.weight')
    pw1, _ = get('v.patch_embd.weight.1')
    pw = (pw0 + pw1).reshape(H, 3 * P * P)                            # temporal slices summed
    pb, _ = get('v.patch_embd.bias')
    h = patches @ pw.T + pb

    # Position embeddings: a 48x48 grid, bilinearly resampled onto the patch grid.
    pe, _ = get('v.position_embd.weight')
    pe = pe.reshape(2304, H)
    PG = 48
    pos = np.zeros((M, H), dtype=np.float32)
    i = 0
    for by in range(prows // G):
        for bx in range(pcols // G):
            for sy in range(G):
                for sx in range(G):
                    pr, pc = by * G + sy, bx * G + sx
                    fy = pr * (PG - 1) / (prows - 1) if prows > 1 else 0.0
                    fx = pc * (PG - 1) / (pcols - 1) if pcols > 1 else 0.0
                    y0, x0 = int(fy), int(fx)
                    y1, x1 = min(y0 + 1, PG - 1), min(x0 + 1, PG - 1)
                    wy, wx = fy - y0, fx - x0
                    pos[i] = ((1 - wy) * ((1 - wx) * pe[y0 * PG + x0] + wx * pe[y0 * PG + x1]) +
                              wy * ((1 - wx) * pe[y1 * PG + x0] + wx * pe[y1 * PG + x1]))
                    i += 1
    h = h + pos

    # 2D rope over the patch grid, rotate_half convention, emb = cat(f, f).
    dim, half = HD // 2, HD // 4
    cos = np.zeros((M, HD), dtype=np.float32)
    sin = np.zeros((M, HD), dtype=np.float32)
    i = 0
    for by in range(prows // G):
        for bx in range(pcols // G):
            for sy in range(G):
                for sx in range(G):
                    r, c = by * G + sy, bx * G + sx
                    for j in range(dim):
                        k = j % half
                        inv = 1.0 / (10000.0 ** ((2 * k) / dim))
                        ang = (r if j < half else c) * inv
                        cos[i, j] = cos[i, j + dim] = np.cos(ang)
                        sin[i, j] = sin[i, j + dim] = np.sin(ang)
                    i += 1

    def rope(v):                     # v: [M, NH, HD]
        a, b = v[..., :HD // 2], v[..., HD // 2:]
        c1, s1 = cos[:, None, :HD // 2], sin[:, None, :HD // 2]
        c2, s2 = cos[:, None, HD // 2:], sin[:, None, HD // 2:]
        return np.concatenate([a * c1 - b * s1, b * c2 + a * s2], axis=-1)

    for L in range(DEPTH):
        p = f'v.blk.{L}.'
        g1, _ = get(p + 'ln1.weight'); b1, _ = get(p + 'ln1.bias')
        g2, _ = get(p + 'ln2.weight'); b2, _ = get(p + 'ln2.bias')
        qw, _ = get(p + 'attn_qkv.weight'); qb, _ = get(p + 'attn_qkv.bias')
        ow, _ = get(p + 'attn_out.weight'); ob, _ = get(p + 'attn_out.bias')
        uw, _ = get(p + 'ffn_up.weight');   ub, _ = get(p + 'ffn_up.bias')
        dw, _ = get(p + 'ffn_down.weight'); db, _ = get(p + 'ffn_down.bias')

        n1 = layer_norm(h, g1, b1)
        qkv = n1 @ qw.reshape(3 * H, H).T + qb
        q = rope(qkv[:, :H].reshape(M, NH, HD))
        k = rope(qkv[:, H:2 * H].reshape(M, NH, HD))
        v = qkv[:, 2 * H:].reshape(M, NH, HD)
        sc = np.einsum('ihd,jhd->hij', q, k) / np.sqrt(HD)       # NON-causal, no mask
        sc = sc - sc.max(-1, keepdims=True)
        e = np.exp(sc); pr = e / e.sum(-1, keepdims=True)
        ctx = np.einsum('hij,jhd->ihd', pr, v).reshape(M, H)
        h = h + (ctx @ ow.reshape(H, H).T + ob)

        n2 = layer_norm(h, g2, b2)
        ff = n2 @ uw.reshape(FF, H).T + ub
        ff = 0.5 * ff * (1 + np.tanh(0.7978845608028654 * (ff + 0.044715 * ff ** 3)))  # gelu_tanh
        h = h + (ff @ dw.reshape(H, FF).T + db)

    # merger: post_ln over hidden, 2x2 merge, mm.0 -> GELU(erf) -> mm.2
    pn_w, _ = get('v.post_ln.weight'); pn_b, _ = get('v.post_ln.bias')
    h = layer_norm(h, pn_w, pn_b).reshape(M // (G * G), H * G * G)
    m0w, _ = get('mm.0.weight'); m0b, _ = get('mm.0.bias')
    m2w, _ = get('mm.2.weight'); m2b, _ = get('mm.2.bias')
    HG = H * G * G
    x = h @ m0w.reshape(HG, HG).T + m0b
    from math import erf as _erf
    x = 0.5 * x * (1.0 + np.vectorize(_erf)(x / np.sqrt(2.0)))       # nn.GELU(), erf form
    out = x @ m2w.reshape(OUT, HG).T + m2b

    gh, gw = prows // G, pcols // G
    with open(out_path, 'wb') as f:
        f.write(struct.pack('<3i', gh, gw, OUT))
        f.write(out.astype(np.float32).tobytes())
    print(f'[ref] grid {gh}x{gw}  tokens {gh*gw}  dim {OUT}  '
          f'range [{out.min():.5g}, {out.max():.5g}]  -> {out_path}')


if __name__ == '__main__':
    main()
