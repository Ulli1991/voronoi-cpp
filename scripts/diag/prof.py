"""Error profile against the exact solution: signed mean and mean |error| in bins of x (or the cell's slot).

    python prof.py <problem> <file.npy> <x0> <x1> <bins> [--mach=m] [--t=t]
"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("d", __file__.rsplit("/", 2)[0] + "/diag_1d.py")
src = open(spec.origin).read().replace("\nmain()\n", "\n")
d = {}
exec(compile(src, spec.origin, "exec"), d)
exact, GX, GW = d["exact"], d["GX"], d["GW"]
pos = [s for s in sys.argv[1:] if not s.startswith("--")]
a = dict(s[2:].split("=") for s in sys.argv[1:] if s.startswith("--"))
problem, path, x0, x1, bins = pos[0], pos[1], float(pos[2]), float(pos[3]), int(pos[4])
mach, t = float(a.get("mach", 1.75)), float(a.get("t", 0.25))
D = np.load(path)
cen, V, W = D[:, 1], D[:, 2], D[:, 3:6].T
pts = cen[:, None] + 0.5 * V[:, None] * GX
E = np.stack([exact(problem, p, t, 0, 0, mach) for p in pts.T], axis=2)
avg = (E * GW).sum(axis=2) / 2
e = W - avg
edges = np.linspace(x0, x1, bins + 1)
g = 1.4
S = W[2] / W[0] ** g
Sx = avg[2] / avg[0] ** g
print("# x cells  rho: mean |e|  v: mean |e|  P: mean |e|  dS/S mean")
for i in range(bins):
    z = (cen >= edges[i]) & (cen < edges[i + 1])
    if not z.any():
        continue
    w = V[z] / V[z].sum()
    print(f"{0.5*(edges[i]+edges[i+1]):.4f} {z.sum():6d}  " + "  ".join(f"{(e[v,z]*w).sum():+.2e} {(np.abs(e[v,z])*w).sum():.2e}" for v in range(3))
          + f"  {((S[z]/Sx[z]-1)*w).sum():+.2e}")
