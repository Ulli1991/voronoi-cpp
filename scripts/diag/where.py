"""Where a 1D Sod or pure-shock error lives: L1 contribution per region, with discontinuity zones separated.

    python where.py <problem> <file.npy> [--k=cells] [--mach=m]

Regions between the exact waves; 'near' zones are +- k cells around a discontinuity. Printed: contribution to L1 for rho v P.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 3)[0] + "/scripts")
import importlib.util

spec = importlib.util.spec_from_file_location("d", __file__.rsplit("/", 2)[0] + "/diag_1d.py")
src = open(spec.origin).read().replace("\nmain()\n", "\n")
d = {}
exec(compile(src, spec.origin, "exec"), d)
exact = d["exact"]
GX, GW = d["GX"], d["GW"]

a = dict(s[2:].split("=") for s in sys.argv[3:] if "=" in s)
problem, path = sys.argv[1:3]
K = int(a.get("k", 16))
mach = float(a.get("mach", 1.75))
t = float(a.get("t", 0.25))
D = np.load(path)
gen, cen, V, W = D[:, 0], D[:, 1], D[:, 2], D[:, 3:6].T
pts = cen[:, None] + 0.5 * V[:, None] * GX
E = np.stack([exact(problem, p, t, 0, 0, mach) for p in pts.T], axis=2)
avg = (E * GW).sum(axis=2) / 2
err = np.abs(W - avg) * V
if problem == "sod":
    from luna.hydro import exact_riemann as er
    WL, WR, x0, _ = er.TORO[1]
    w = er.waves(WL, WR, 1.4)
    head, tail = x0 + t * np.array(w["left"])
    con = x0 + t * w["u"]
    sh = x0 + t * np.array(w["right"]).ravel()[-1]
    marks = [("left", 0, head), ("fan", head, tail), ("tail-contact", tail, con), ("contact-shock", con, sh), ("ahead", sh, 1.0)]
    disc = {"contact": con, "shock": sh}
else:
    s = mach * np.sqrt(1.4)
    sh = 0.1 + s * t
    marks = [("left", 0.0, 0.1), ("swept", 0.1, sh), ("ahead", sh, 1.0)]
    disc = {"shock": sh}
near = np.zeros(len(cen), bool)
for name, x in disc.items():
    i = np.searchsorted(cen, x)
    z = np.zeros(len(cen), bool)
    z[max(i - K, 0):i + K] = True
    near |= z
    print(f"near {name:14s} x={x:.5f} {' '.join(f'{e:.3e}' for e in err[:, z].sum(axis=1))}  width {cen[z].max()-cen[z].min():.2e}")
for name, lo, hi in marks:
    z = (cen >= lo) & (cen < hi) & ~near
    print(f"away {name:14s}           {' '.join(f'{e:.3e}' for e in err[:, z].sum(axis=1))}  cells {z.sum()}")
print(f"total {' '.join(f'{e:.3e}' for e in err.sum(axis=1))}")
