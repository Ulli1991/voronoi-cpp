"""Woodward-Colella: L1 by region of one moving run against another (cell means), against the LUNA reference.

    python ref_cross.py <a.npy> <b.npy> [refs dir]
"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("c", __file__.rsplit("/", 2)[0] + "/compare_1d.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
np.seterr(all="ignore")
p = "woodward-colella"
a = sys.argv[1]
b = sys.argv[2]
ra, ma = c.ours(a, p)
rb, mb = c.ours(b, p)


class F:
    def __init__(self, f):
        self.f = f
        self.breaks = f.edges

    def __call__(self, x):
        return self.f(x)


ref = c.Reference(f"{sys.argv[3] if len(sys.argv) > 3 else '/raven/u/uli/voronoi-cpp/build-1d/runs/refs'}/ref_{p}.npz")
print("region   a-b rho v P (cross)            a-LUNAref rho v P            b-LUNAref rho v P")
for lo, hi in ((0, 1), (0, 0.6), (0.6, 0.7), (0.7, 0.75), (0.75, 0.8), (0.8, 0.87)):
    ab = c.l1(ra, F(rb), p, (lo, hi))
    ar = c.l1(ra, ref, p, (lo, hi))
    br = c.l1(rb, ref, p, (lo, hi))
    print(f"[{lo},{hi}] " + " ".join(f"{e:.3e}" for e in ab) + " | " + " ".join(f"{e:.3e}" for e in ar) + " | " + " ".join(f"{e:.3e}" for e in br))
