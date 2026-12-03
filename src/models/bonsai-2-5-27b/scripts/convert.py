# GGUF (Ternary-Bonsai-2.5-27B, Q2_0) -> the port's packed files.
#
#   model.tqb      every tensor of the text model. Q2_0 ternary weights are repacked losslessly:
#                  base-3, 5 trits per byte (TQ1_0-style digit coding), 4 Q2_0 blocks (256 weights) per
#                  60-byte superblock = 1.875 bits/weight (Q2_0 itself is 2.25). F32 tensors stay F32.
#   tokenizer.tkb  vocab, token types, merges, EOG ids (from the GGUF tokenizer metadata).
#
# Superblock layout (row-major: row r of a [K, N] weight is K/256 superblocks, 60 B each):
#   bytes  0..47  4 x 12 main bytes; block k uses bytes 12k..12k+11 = uints 3k..3k+2. In uint u (0..2),
#                 byte lane L (0..3), digit i (0..4) is weight 4*(5u+i) + L, so one digit plane of one uint
#                 is 4 consecutive weights (a char4 of activations): weights 0..59
#   bytes 48..51  tail byte per block (byte k = block k): digit i (0..3) is weight 60 + i
#   bytes 52..59  4 x fp16 block scales (Q2_0 d, copied bit-exactly)
# digit = Q2_0 code (0,1,2 -> weight -1,0,+1 times d); byte = ceil(sum d_i 3^(4-i) * 256 / 243),
# decoded on the GPU as digit_i = (((byte * 3^i) & 255) * 3) >> 8.
#
# Only numpy is needed. Usage: python3 convert.py MODEL.gguf OUT_DIR
import json, os, struct, sys
import numpy as np

GGUF_TYPES = {0: 'u8', 1: 'i8', 2: 'u16', 3: 'i16', 4: 'u32', 5: 'i32', 6: 'f32', 7: 'bool', 8: 'str',
              9: 'arr', 10: 'u64', 11: 'i64', 12: 'f64'}
SCALAR = {'u8': '<B', 'i8': '<b', 'u16': '<H', 'i16': '<h', 'u32': '<I', 'i32': '<i', 'f32': '<f',
          'bool': '<?', 'u64': '<Q', 'i64': '<q', 'f64': '<d'}
GGML_F32, GGML_Q2_0 = 0, 42  # ggml_type ids


class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.mm = np.memmap(path, dtype=np.uint8, mode='r')
        self.pos = 0

    def read(self, n):
        b = bytes(self.mm[self.pos:self.pos + n]); self.pos += n; return b

    def scalar(self, t):
        fmt = SCALAR[t]; n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(n))[0]

    def string(self):
        n = self.scalar('u64'); return self.read(n).decode('utf-8', errors='surrogatepass')

    def value(self, t):
        if t == 'str':
            return self.string()
        if t == 'arr':
            et = GGUF_TYPES[self.scalar('u32')]; n = self.scalar('u64')
            if et == 'str':
                return [self.string() for _ in range(n)]
            dt = np.dtype(SCALAR[et]); a = np.frombuffer(self.mm[self.pos:self.pos + n * dt.itemsize], dtype=dt)
            self.pos += n * dt.itemsize
            return a.copy()
        return self.scalar(t)


def parse_gguf(path):
    r = Reader(path)
    assert r.read(4) == b'GGUF', 'not a GGUF file'
    ver = r.scalar('u32'); assert ver == 3, ver
    n_t = r.scalar('u64'); n_kv = r.scalar('u64')
    kv = {}
    for _ in range(n_kv):
        k = r.string(); t = GGUF_TYPES[r.scalar('u32')]; kv[k] = r.value(t)
    tensors = []
    for _ in range(n_t):
        name = r.string(); nd = r.scalar('u32'); ne = [r.scalar('u64') for _ in range(nd)]
        typ = r.scalar('u32'); off = r.scalar('u64')
        tensors.append((name, ne, typ, off))
    align = kv.get('general.alignment', 32)
    data0 = (r.pos + align - 1) // align * align
    return r.mm, kv, tensors, data0


POW = np.array([81, 27, 9, 3, 1], dtype=np.int32)


def pack_q2_0(raw, K, N):
    """raw: uint8 [N * K/64 * 18] Q2_0 blocks -> uint8 [N * K/256 * 60] superblocks."""
    nb = N * K // 64
    blk = raw.reshape(nb, 18)
    d = blk[:, 0:2].copy()                       # fp16 bits
    qs = blk[:, 2:18]
    codes = np.empty((nb, 64), dtype=np.uint8)
    for s in range(4):
        codes[:, s::4] = (qs >> (2 * s)) & 3      # element j: byte j/4, shift 2*(j%4)
    if (codes == 3).any():
        raise SystemExit('Q2_0 code 3 found: weights are not ternary, base-3 repack impossible')
    c = codes.astype(np.int32)
    main5 = c[:, :60].reshape(nb, 3, 5, 4)                       # weight 4*(5u+i)+L -> [u, i, L]
    v = (main5 * POW[None, None, :, None]).sum(axis=2)          # [nb, 3, 4] = byte 4u+L
    main = ((v * 256 + 242) // 243).astype(np.uint8).reshape(nb, 12)
    tv = (c[:, 60:64] * POW[None, :4]).sum(axis=1)
    tail = ((tv * 256 + 242) // 243).astype(np.uint8)
    nsb = nb // 4
    out = np.empty((nsb, 60), dtype=np.uint8)
    out[:, 0:48] = main.reshape(nsb, 48)
    out[:, 48:52] = tail.reshape(nsb, 4)
    out[:, 52:60] = d.reshape(nsb, 8)
    return out.reshape(-1)


def main():
    src, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    mm, kv, tensors, data0 = parse_gguf(src)
    assert kv['general.architecture'] == 'qwen35'
    meta = {
        'n_layer': int(kv['qwen35.block_count']), 'n_embd': int(kv['qwen35.embedding_length']),
        'n_ff': int(kv['qwen35.feed_forward_length']), 'n_head': int(kv['qwen35.attention.head_count']),
        'n_head_kv': int(kv['qwen35.attention.head_count_kv']), 'head_dim': int(kv['qwen35.attention.key_length']),
        'n_rot': int(kv['qwen35.rope.dimension_count']), 'rope_base': float(kv['qwen35.rope.freq_base']),
        'rope_sections': [int(x) for x in kv['qwen35.rope.dimension_sections']],
        'eps': float(kv['qwen35.attention.layer_norm_rms_epsilon']),
        'ssm_conv': int(kv['qwen35.ssm.conv_kernel']), 'ssm_state': int(kv['qwen35.ssm.state_size']),
        'ssm_groups': int(kv['qwen35.ssm.group_count']), 'ssm_dt_rank': int(kv['qwen35.ssm.time_step_rank']),
        'ssm_inner': int(kv['qwen35.ssm.inner_size']),
        'full_attn_interval': int(kv['qwen35.full_attention_interval']),
        'hadamard_block': int(kv['prism.hadamard.block_size']),
        'hadamard_sign_widths': [int(x) for x in kv['prism.hadamard.sign_widths']],
        'hadamard_gdn_v_grouped': bool(kv['prism.hadamard.gdn_v_grouped']),
        'vocab': len(kv['tokenizer.ggml.tokens']),
    }
    assert kv['prism.hadamard.transform'] == 'normalized-sylvester-walsh-hadamard'
    assert kv['prism.hadamard.sign_mode'] == 'explicit'
    rot_names = set(kv['prism.hadamard.weight_names'])
    inv = kv['prism.hadamard.inverse_weight_names']
    inv_names = set([inv] if isinstance(inv, str) else inv)
    signs = kv['prism.hadamard.sign_values'].astype(np.float32)

    # pass 1: layout (offsets 4096-aligned, relative to the data base); pass 2: pack and write one
    # tensor at a time, so memory stays at one tensor (the converter never holds the whole model)
    entries = {}
    jobs = []
    off = 0

    def add(name, nbytes, info, job):
        nonlocal off
        off = (off + 4095) // 4096 * 4096
        info['offset'] = off; info['nbytes'] = int(nbytes)
        entries[name] = info; jobs.append((off, job)); off += nbytes

    add('hadamard.signs', signs.nbytes, {'type': 'f32', 'ne': [int(signs.size)]}, lambda: signs)
    for name, ne, typ, toff in tensors:
        if name.startswith('mtp.') or '.nextn.' in name:
            continue
        n = int(np.prod(ne))
        if typ == GGML_F32:
            add(name, n * 4, {'type': 'f32', 'ne': [int(x) for x in ne]},
                lambda toff=toff, n=n: np.frombuffer(mm[data0 + toff:data0 + toff + n * 4], dtype=np.float32))
        else:
            if typ != GGML_Q2_0:
                raise SystemExit('unexpected tensor type %d for %s' % (typ, name))
            K, N = int(ne[0]), int(np.prod(ne[1:]))
            if K % 256 != 0:
                raise SystemExit('unsupported row size %d for %s' % (K, name))
            nbytes = N * K // 64 * 18
            add(name, N * K // 256 * 60, {'type': 'tq', 'ne': [K, N], 'rot': name in rot_names, 'inv': name in inv_names},
                lambda toff=toff, nbytes=nbytes, K=K, N=N: pack_q2_0(np.asarray(mm[data0 + toff:data0 + toff + nbytes]), K, N))

    used = set(entries) - {'hadamard.signs'}
    print('keys: %d total, %d used' % (len(tensors), len(used)))
    meta['tensors'] = entries
    hdr = json.dumps(meta).encode()
    head = b'TQB1' + struct.pack('<Q', len(hdr)) + hdr
    base = (len(head) + 4095) // 4096 * 4096
    tmp_path = os.path.join(outdir, 'model.tqb.tmp')
    with open(tmp_path, 'wb') as f:
        f.write(head + b'\0' * (base - len(head)))
        for (o, job), name in zip(jobs, entries):
            arr = job()
            assert arr.nbytes == entries[name]['nbytes'], name
            f.seek(base + o); f.write(arr.tobytes())
            print('packed', name, entries[name]['ne'], flush=True)
        f.truncate(base + off)
    os.replace(tmp_path, os.path.join(outdir, 'model.tqb'))
    # tensor offsets are relative to base = round_up(12 + header length, 4096)

    # tokenizer
    toks = kv['tokenizer.ggml.tokens']; types = kv['tokenizer.ggml.token_type']; merges = kv['tokenizer.ggml.merges']
    eog_names = {'<|endoftext|>', '<|im_end|>', '<|fim_pad|>', '<|repo_name|>', '<|file_sep|>', '<|eot_id|>',
                 '<|end|>', '<|eom_id|>', '<|end_of_text|>'}
    eog = sorted(set([int(kv['tokenizer.ggml.eos_token_id'])] + [i for i, t in enumerate(toks) if t in eog_names]))
    with open(os.path.join(outdir, 'tokenizer.tkb'), 'wb') as f:
        f.write(b'TKB1' + struct.pack('<III', len(toks), len(merges), len(eog)))
        f.write(struct.pack('<%dI' % len(eog), *eog))
        for t, ty in zip(toks, types):
            b = t.encode('utf-8', errors='surrogatepass'); f.write(struct.pack('<iH', int(ty), len(b)) + b)
        for m in merges:
            b = m.encode('utf-8', errors='surrogatepass'); f.write(struct.pack('<H', len(b)) + b)
    print('eog ids', eog)


if __name__ == '__main__':
    main()
