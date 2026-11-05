"""Prints cells near x (or by slot range) of a hydro_1d .npy: slot, generator offset, V ratio, W.

    python show.py <file.npy> <i0> <i1> [step]
"""
import sys

import numpy as np

d = np.load(sys.argv[1])
i0, i1 = int(sys.argv[2]), int(sys.argv[3])
st = int(sys.argv[4]) if len(sys.argv) > 4 else 1
med = np.median(d[i0:i1, 2])
for i in range(i0, i1, st):
    x, c, V, r, u, p = d[i]
    print(f"{i:7d} x={x:.7f} V/med={V/med:.4f} c/V={(c-x)/V:+.3f} rho={r:.7f} u={u:.7f} P={p:.7f} s={np.log(p/r**1.4):+.6f}")
