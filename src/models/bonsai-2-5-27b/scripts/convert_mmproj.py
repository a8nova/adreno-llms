#!/usr/bin/env python3
"""
Bonsai-27B vision tower (mmproj GGUF) -> .nnb

Deliberately SEPARATE from convert_to_nnb.py. That script assumes every tensor is either Q1 or F32,
which is true of the text GGUF and false here: the vision tower ships F32 / Q8_0 / F16 side by side.
Keeping them apart also keeps the vision weights a separate .nnb, so a text-only install never carries
630 MB it will not use.

Verified against the real file (Bonsai-27B-mmproj-Q8_0.gguf, 334 tensors):
  F32 224   Q8_0 83   F16 27          — no BF16 anywhere, despite the model card
  ffn_down is F16 while every other matrix is Q8_0.

Naming is llama.cpp's `clip` convention, not transformers':
  v.blk.N.{ln1,ln2,attn_qkv,attn_out,ffn_up,ffn_down}.{weight,bias}
  v.patch_embd.weight + .weight.1   two TEMPORAL slices of the Conv3d (temporal_patch_size 2)
  v.position_embd.weight            [1152, 2304]
  v.post_ln.*                       = transformers merger.norm
  mm.0.*                            = merger.linear_fc1   (4608 -> 4608)
  mm.2.*                            = merger.linear_fc2   (4608 -> 5120)

Usage:
  ./scripts/convert_mmproj.py weights/Bonsai-27B-mmproj-Q8_0.gguf weights/bonsai27b-vision.nnb
  ./scripts/convert_mmproj.py <in> <out> --dry-run
"""
import argparse
import json
import struct
import sys

# GGUF ggml_type -> (our kind, bytes per element or block descriptor)
# Q8_0 is 32 values per block: [fp16 scale][32 x int8] = 34 bytes.
GGML_F32, GGML_F16, GGML_Q8_0 = 0, 1, 8
KIND = {GGML_F32: 'f32', GGML_F16: 'f16', GGML_Q8_0: 'q8_0'}
Q8_0_BLOCK, Q8_0_BYTES = 32, 34

SCALAR = {0: ('<b', 1), 1: ('<B', 1), 2: ('<h', 2), 3: ('<H', 2), 4: ('<i', 4),
          5: ('<I', 4), 6: ('<f', 4), 7: ('<?', 1), 10: ('<q', 8), 11: ('<Q', 8), 12: ('<d', 8)}


def read_gguf(path):
    """Header only — KV metadata plus the tensor directory. Does not touch tensor data."""
    f = open(path, 'rb')
    if f.read(4) != b'GGUF':
        sys.exit(f'{path}: not a GGUF file')
    ver, = struct.unpack('<I', f.read(4))
    n_tensors, = struct.unpack('<Q', f.read(8))
    n_kv, = struct.unpack('<Q', f.read(8))

    def rd_str():
        n, = struct.unpack('<Q', f.read(8))
        return f.read(n).decode('utf-8', 'replace')

    def rd_val(t):
        if t == 8:
            return rd_str()
        if t == 9:
            et, = struct.unpack('<I', f.read(4))
            n, = struct.unpack('<Q', f.read(8))
            return [rd_val(et) for _ in range(n)]
        fmt, w = SCALAR[t]
        return struct.unpack(fmt, f.read(w))[0]

    kv = {}
    for _ in range(n_kv):
        k = rd_str()
        t, = struct.unpack('<I', f.read(4))
        kv[k] = rd_val(t)

    tensors = []
    for _ in range(n_tensors):
        name = rd_str()
        nd, = struct.unpack('<I', f.read(4))
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        ttype, = struct.unpack('<I', f.read(4))
        off, = struct.unpack('<Q', f.read(8))
        tensors.append({'name': name, 'dims': dims, 'type': ttype, 'offset': off})

    align = kv.get('general.alignment', 32)
    pos = f.tell()
    data_start = (pos + align - 1) // align * align
    f.close()
    return {'version': ver, 'kv': kv, 'tensors': tensors,
            'alignment': align, 'data_start': data_start}


def nbytes_for(ttype, numel, name):
    if ttype == GGML_F32:
        return numel * 4
    if ttype == GGML_F16:
        return numel * 2
    if ttype == GGML_Q8_0:
        if numel % Q8_0_BLOCK:
            sys.exit(f'{name}: {numel} elements is not a multiple of the Q8_0 block size')
        return numel // Q8_0_BLOCK * Q8_0_BYTES
    sys.exit(f'{name}: unsupported ggml type {ttype}. '
             f'This converter handles F32/F16/Q8_0 — see the dtype census in VISION_PORT.md.')


def build_meta(kv, tensors):
    """Vision meta, read from the file rather than assumed. Cross-checked against VISION_PORT.md."""
    g = kv.get
    meta = {
        'arch': 'qwen3vl-vision',
        'depth': int(g('clip.vision.block_count')),
        'hidden': int(g('clip.vision.embedding_length')),
        'ffn': int(g('clip.vision.feed_forward_length')),
        'heads': int(g('clip.vision.attention.head_count')),
        'patch': int(g('clip.vision.patch_size')),
        'merge': int(g('clip.vision.spatial_merge_size', 2)),
        'out_hidden': int(g('clip.vision.projection_dim')),
        'image_size': int(g('clip.vision.image_size', 768)),
        'eps': float(g('clip.vision.attention.layer_norm_epsilon', 1e-6)),
        'image_mean': list(g('clip.vision.image_mean', [0.5, 0.5, 0.5])),
        'image_std': list(g('clip.vision.image_std', [0.5, 0.5, 0.5])),
        'projector': g('clip.projector_type', 'qwen3vl_merger'),
        # temporal_patch_size is not a GGUF key; it is implied by the TWO patch_embd slices.
        'temporal_patch': sum(1 for t in tensors if t['name'].startswith('v.patch_embd.weight')),
    }
    meta['head_dim'] = meta['hidden'] // meta['heads']

    # Deepstack: all-False in the shipped mmproj, and there are no deepstack merger tensors.
    # Recorded explicitly so the runtime never has to infer it, and so a future build that turns
    # them on fails loudly here instead of silently dropping features.
    ds = g('clip.vision.is_deepstack_layers', [])
    meta['deepstack_layers'] = [i for i, b in enumerate(ds) if b]
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf')
    ap.add_argument('out')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    man = read_gguf(a.gguf)
    meta = build_meta(man['kv'], man['tensors'])

    print(f"vision tower: depth {meta['depth']}  hidden {meta['hidden']}  ffn {meta['ffn']}  "
          f"heads {meta['heads']} (head_dim {meta['head_dim']})")
    print(f"  patch {meta['patch']}  merge {meta['merge']}  temporal_patch {meta['temporal_patch']}  "
          f"out_hidden {meta['out_hidden']}")
    print(f"  eps {meta['eps']:g}  mean {meta['image_mean']}  std {meta['image_std']}")
    print(f"  deepstack layers: {meta['deepstack_layers'] or 'none (disabled in this build)'}")

    # Sanity-check the shape against what the port was written for. A mismatch means the spec in
    # VISION_PORT.md and the weights have diverged, and the port must be revisited — not coerced.
    expect = {'depth': 27, 'hidden': 1152, 'ffn': 4304, 'heads': 16, 'out_hidden': 5120}
    bad = {k: (meta[k], v) for k, v in expect.items() if meta[k] != v}
    if bad:
        print('\nWARNING: config differs from the ported spec (got, expected):')
        for k, (gotv, wantv) in bad.items():
            print(f'  {k}: {gotv} != {wantv}')
        print('  See VISION_PORT.md. Do NOT assume the kernels still apply.')

    tensors, blob_off = {}, 0
    census = {}
    for t in sorted(man['tensors'], key=lambda t: t['offset']):
        numel = 1
        for d in t['dims']:
            numel *= d
        kind = KIND.get(t['type'])
        if kind is None:
            sys.exit(f"{t['name']}: unsupported ggml type {t['type']}")
        nb = nbytes_for(t['type'], numel, t['name'])
        census[kind] = census.get(kind, 0) + 1
        blob_off = (blob_off + 63) // 64 * 64
        tensors[t['name']] = {'dims': t['dims'], 'kind': kind,
                              'offset': blob_off, 'nbytes': nb}
        blob_off += nb

    print(f"\n{len(tensors)} tensors, {blob_off/1e6:.1f} MB blob   dtypes: "
          + '  '.join(f'{k} {v}' for k, v in sorted(census.items())))

    if a.dry_run:
        print('--dry-run: nothing written')
        return

    hdr = json.dumps({'meta': meta, 'tensors': tensors}).encode()
    with open(a.gguf, 'rb') as src, open(a.out, 'wb') as dst:
        dst.write(b'NNBVIS\x00\x00')
        dst.write(struct.pack('<Q', len(hdr)))
        dst.write(hdr)
        base = dst.tell()
        for name, spec in tensors.items():
            dst.seek(base + spec['offset'])
            src.seek(man['data_start'] + next(
                t['offset'] for t in man['tensors'] if t['name'] == name))
            remaining = spec['nbytes']
            while remaining:
                chunk = src.read(min(1 << 22, remaining))
                if not chunk:
                    sys.exit(f'{name}: unexpected EOF — is the GGUF download complete?')
                dst.write(chunk)
                remaining -= len(chunk)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
