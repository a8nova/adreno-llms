#!/usr/bin/env python3
"""Diff a device vision dump against the numpy oracle. Both are [gh,gw,dim] + fp32 embeddings."""
import struct, sys
import numpy as np

def load(p):
    with open(p,'rb') as f:
        gh,gw,dim = struct.unpack('<3i', f.read(12))
        a = np.frombuffer(f.read(), dtype=np.float32)
    return gh,gw,dim,a.reshape(gh*gw,dim)

dg,dw,dd,D = load(sys.argv[1])
rg,rw,rd,R = load(sys.argv[2])
print(f"device  grid {dg}x{dw}  tokens {dg*dw}  dim {dd}")
print(f"ref     grid {rg}x{rw}  tokens {rg*rw}  dim {rd}")
if (dg,dw,dd) != (rg,rw,rd):
    sys.exit("*** SHAPE MISMATCH — preprocessing/grid differs, stop here ***")

diff = np.abs(D-R); den = np.maximum(np.abs(R), 1e-3)
rel = diff/den
print(f"\nmax abs diff   {diff.max():.4g}")
print(f"max rel diff   {rel.max():.4g}")
print(f"mean rel diff  {rel.mean():.4g}")
# cosine similarity per token — the metric that matters for whether the LM can read it
cs = (D*R).sum(1)/(np.linalg.norm(D,axis=1)*np.linalg.norm(R,axis=1)+1e-9)
print(f"cosine sim     min {cs.min():.6f}   mean {cs.mean():.6f}")
ok = rel.max() < 0.05 and cs.min() > 0.99
print("\n" + ("PASS — device matches the oracle" if ok else "FAIL — device diverges from the oracle"))
if not ok:
    worst = np.unravel_index(np.argmax(rel), rel.shape)
    print(f"  worst element: token {worst[0]}, dim {worst[1]}   device {D[worst]:.6g}  ref {R[worst]:.6g}")
    print(f"  tokens with cosine < 0.99: {(cs<0.99).sum()} of {len(cs)}")
