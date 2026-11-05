"""Diagnosis of the 1D moving mesh (branch dim-1d-diag): L1 of a hydro_1d .npy against an exact solution.

    python diag_1d.py <problem> <file.npy> [--amp=a] [--boost=u] [--t=t] [--mach=m]

Prints L1 rho v P of the cell means against the exact cell averages over the run's own cells (4-point Gauss-Legendre),
weighted by V. Problems: sound, simple, entropy, shock, sod. Sod uses LUNA's exact solver (PYTHONPATH).
"""
import sys

import numpy as np

G = 1.4
GX, GW = np.polynomial.legendre.leggauss(4)


def simple(x, t, a):
    x0 = (x - t) % 1.0
    for _ in range(60):
        c = 1 + a * np.sin(2 * np.pi * x0)
        f = x0 + (6 * c - 5) * t - x
        f = f - np.round(f)
        x0 = x0 - f / (1 + 6 * t * a * 2 * np.pi * np.cos(2 * np.pi * x0))
    c = 1 + a * np.sin(2 * np.pi * x0)
    rho = c ** 5
    return np.stack([rho, 5 * (c - 1), rho ** G / G])


def exact(problem, x, t, amp, boost, mach):
    y = x - boost * t
    if problem == "sound":
        s = amp * np.sin(2 * np.pi * (y - t))
        out = np.stack([1 + s, s, (1 + G * s) / G])
    elif problem == "simple":
        out = simple(y, t, amp)
    elif problem == "entropy":
        out = np.stack([1 + amp * np.sin(2 * np.pi * y), 0 * y, 1 + 0 * y])
    elif problem == "shock":
        m2 = mach * mach
        s = mach * np.sqrt(G)
        rho2 = (G + 1) * m2 / ((G - 1) * m2 + 2)
        p2 = (2 * G * m2 - (G - 1)) / (G + 1)
        v2 = s * (1 - 1 / rho2)
        left = y < 0.1 + s * t
        out = np.stack([np.where(left, rho2, 1.0), np.where(left, v2, 0.0), np.where(left, p2, 1.0)])
    elif problem == "sod":
        from luna.hydro import exact_riemann as er
        WL, WR, x0, t0 = er.TORO[1]
        out = np.stack(er.sample(WL, WR, G, (y - x0) / t)[:3])
    out[1] = out[1] + boost
    return out


def main():
    a = dict(s[2:].split("=") for s in sys.argv[3:] if "=" in s)
    problem, path = sys.argv[1:3]
    amp, boost, mach = float(a.get("amp", 0.1)), float(a.get("boost", 0)), float(a.get("mach", 1.75))
    t = float(a.get("t", {"sound": 1.0, "simple": 0.2, "entropy": 1.0, "shock": 0.25, "sod": 0.25}[problem]))
    d = np.load(path)
    cen, V, W = d[:, 1], d[:, 2], d[:, 3:6].T
    pts = cen[:, None] + 0.5 * V[:, None] * GX
    E = np.stack([exact(problem, p, t, amp, boost, mach) for p in pts.T], axis=2)
    avg = (E * GW).sum(axis=2) / 2
    err = np.abs(W - avg)
    print(" ".join(f"{e:.4e}" for e in (err * V).sum(axis=1) / V.sum()), " Linf", " ".join(f"{e:.2e}" for e in err.max(axis=1)))


main()
