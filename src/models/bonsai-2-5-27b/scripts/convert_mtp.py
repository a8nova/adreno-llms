# MTP draft head: Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf -> weights/mtp.tqb (optional; the engine runs without it).
#
#   python3 scripts/convert_mtp.py weights/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf weights/mtp.tqb \
#       [--check weights/Ternary-Bonsai-2.5-27B-Q2_0.gguf]
#
# The -mtp file is the same model plus one draft layer, blk.64 (qwen35.nextn_predict_layers = 1): Q4_0 matrices
# and F32 norms. Only that layer goes into mtp.tqb, so model.tqb (from the plain Q2_0 file) is shared by both
# modes. --check hashes every tensor of the plain GGUF against the -mtp one and refuses to write if any of the
# main model's tensors differ (then mtp.tqb would not belong to model.tqb).
#
# mtp.tqb: b'TQB2' + u64 header length + JSON header {n_layer, n_mtp, tensors: {name: {type, ne, offset,
# nbytes}}}, data 4096-aligned after the header. Q4_0 packing (pack_q4_0):
# groups of 8 blocks (256 weights): nibble plane uint4 [(g*8 + b)*N + r] (the block's 16 qs bytes as stored),
# then scale plane 8 x fp16 [g*N + r]. Read by the q4_gemv / q4q_gemv kernels.
import hashlib
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import parse_gguf  # noqa: E402

GGML_F32, GGML_Q4_0, GGML_Q2_0 = 0, 2, 42
BLOCK = {GGML_F32: (1, 4), GGML_Q4_0: (32, 18), GGML_Q2_0: (64, 18)}   # (weights per block, bytes per block)


def nbytes(ne, typ):
    n = int(np.prod(ne)); w, b = BLOCK[typ]
    return n // w * b


def pack_q4_0(raw, K, N):
    G = K // 256
    blk = raw.reshape(N, G, 8, 18)
    qs = np.ascontiguousarray(blk[:, :, :, 2:18].transpose(1, 2, 0, 3))   # [G, 8, N, 16]
    d = np.ascontiguousarray(blk[:, :, :, 0:2].transpose(1, 0, 2, 3))     # [G, N, 8, 2]
    return np.concatenate([qs.reshape(-1), d.reshape(-1)])


def main():
    args = sys.argv[1:]
    check = None
    if '--check' in args:
        i = args.index('--check'); check = args[i + 1]; del args[i:i + 2]
    src, out = args
    mm, kv, tensors, data0 = parse_gguf(src)
    assert kv['general.architecture'] == 'qwen35'
    n_mtp = int(kv.get('qwen35.nextn_predict_layers', 0))
    if n_mtp != 1:
        raise SystemExit('expected one MTP layer, found %d' % n_mtp)
    n_layer = int(kv['qwen35.block_count']) - n_mtp
    pre = 'blk.%d.' % n_layer

    if check:
        mm2, kv2, t2, d2 = parse_gguf(check)
        if int(kv2['qwen35.block_count']) != n_layer:
            raise SystemExit('the plain model has %d layers, the -mtp main model %d' % (kv2['qwen35.block_count'], n_layer))
        mine = {name: (ne, typ, off) for name, ne, typ, off in tensors}
        same = diff = 0; bad = []
        for name, ne, typ, off in t2:
            if name not in mine:
                bad.append(name + ' (missing in -mtp)'); continue
            ne1, typ1, off1 = mine[name]
            if list(ne1) != list(ne) or typ1 != typ:
                bad.append(name + ' (shape/type)'); continue
            n = nbytes(ne, typ)
            h1 = hashlib.sha256(mm[data0 + off1:data0 + off1 + n]).hexdigest()
            h2 = hashlib.sha256(mm2[d2 + off:d2 + off + n]).hexdigest()
            if h1 == h2: same += 1
            else: diff += 1; bad.append(name)
        extra = [n for n in mine if n not in {x[0] for x in t2}]
        print('per-tensor check vs %s: %d of %d main-model tensors byte-identical, %d differ; only in -mtp: %d tensors (%s...)'
              % (os.path.basename(check), same, len(t2), diff, len(extra), ', '.join(sorted(extra)[:3])))
        if bad:
            raise SystemExit('main-model tensors differ: ' + ', '.join(bad[:10]))
        if any(not n.startswith(pre) for n in extra):
            raise SystemExit('tensors only in -mtp outside %s: %s' % (pre, [n for n in extra if not n.startswith(pre)]))
        kdiff = sorted(k for k in set(kv) | set(kv2) if not k.startswith('general.') and
                       str(kv.get(k)) != str(kv2.get(k)))
        print('metadata keys that differ (besides general.*):', kdiff)

    entries, jobs, off = {}, [], 0
    for name, ne, typ, toff in tensors:
        if not name.startswith(pre):
            continue
        if typ == GGML_Q4_0:
            K, N = int(ne[0]), int(np.prod(ne[1:]))
            if K % 256:
                raise SystemExit('unsupported row size %d for %s' % (K, name))
            n = N * K // 32 * 18
            entries[name] = {'type': 'q4', 'ne': [K, N], 'offset': off, 'nbytes': n}
            jobs.append((off, lambda toff=toff, n=n, K=K, N=N: pack_q4_0(np.asarray(mm[data0 + toff:data0 + toff + n]), K, N)))
        elif typ == GGML_F32:
            n = int(np.prod(ne)) * 4
            entries[name] = {'type': 'f32', 'ne': [int(x) for x in ne], 'offset': off, 'nbytes': n}
            jobs.append((off, lambda toff=toff, n=n: np.asarray(mm[data0 + toff:data0 + toff + n])))
        else:
            raise SystemExit('unexpected type %d for %s' % (typ, name))
        off = (off + n + 4095) // 4096 * 4096
    meta = {'n_layer': n_layer, 'n_mtp': n_mtp, 'tensors': entries}
    hdr = json.dumps(meta).encode()
    head = b'TQB2' + struct.pack('<Q', len(hdr)) + hdr
    base = (len(head) + 4095) // 4096 * 4096
    tmp = out + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(head); f.write(b'\0' * (base - len(head)))
        for o, job in jobs:
            f.seek(base + o); f.write(np.ascontiguousarray(job()).tobytes())
        f.truncate(base + off)
    os.replace(tmp, out)
    print('wrote %s: %d tensors of %s, %.1f MB' % (out, len(entries), pre.rstrip('.'), os.path.getsize(out) / 1e6))


if __name__ == '__main__':
    main()
