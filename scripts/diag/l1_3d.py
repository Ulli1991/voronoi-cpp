"""L1 of a hydro_wave3d .npy against the exact solution, at the cell centroid, V weighted: rho, v (|vx| for simple, tube; both for vortex), P.

    python l1_3d.py <simple|vortex|tube> <file.npy> [--amp=a] [--t=t]
"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("d", __file__.rsplit("/", 2)[0] + "/diag_1d.py")
src = open(spec.origin).read().replace("\nmain()\n", "\n")
m = {}
exec(compile(src, spec.origin, "exec"), m)
a = dict(s[2:].split("=") for s in sys.argv[3:] if "=" in s)
problem, path = sys.argv[1:3]
amp = float(a.get("amp", 0.1))
d = np.load(path)
x, y, V = d[:, 0], d[:, 1], d[:, 2]
W = d[:, 3:7].T
G = 1.4
if problem == "sound":
    t = float(a.get("t", 1.0))
    q = amp * np.sin(2 * np.pi * (x - t))
    err = np.stack([W[0] - 1 - q, W[1] - q, W[3] - (1 + G * q) / G])
elif problem == "simple":
    t = float(a.get("t", 0.2))
    E = m["simple"](x, t, amp)
    err = np.stack([W[0] - E[0], W[1] - E[1], W[3] - E[2]])
elif problem == "vortex":
    beta = 5.0
    r2 = x * x + y * y
    T = 1 - (G - 1) * beta ** 2 / (8 * G * np.pi ** 2) * np.exp(1 - r2)
    rho = T ** (1 / (G - 1))
    w = beta / (2 * np.pi) * np.exp(0.5 * (1 - r2))
    err = np.stack([W[0] - rho, np.hypot(W[1] + w * y, W[2] - w * x), W[3] - rho * T])
else:
    t = float(a.get("t", 0.25))
    from luna.hydro import exact_riemann as er
    WL, WR, x0, _ = er.TORO[1]
    u = np.abs(x - 1.0)  # distance from the mid-plane; the tube at 0.5 from it, left state inside
    s = 0.5 + 0 * u
    out = np.stack(er.sample(WL, WR, G, (u - 0.5 + x0 - x0) / t)[:3])
    sign = np.sign(x - 1.0)
    err = np.stack([W[0] - out[0], W[1] - sign * out[1], W[3] - out[2]])
l1 = (np.abs(err) * V).sum(axis=1) / V.sum()
l2 = np.sqrt((err ** 2 * V).sum(axis=1) / V.sum())
print(" ".join(f"{e:.4e}" for e in l1), " L2", " ".join(f"{e:.3e}" for e in l2), " Linf", " ".join(f"{e:.3e}" for e in np.abs(err).max(axis=1)))
