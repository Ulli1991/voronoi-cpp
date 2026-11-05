"""Field L1 of a Sod .npy against exact (norm of compare_1d.py), and per region; entropy noise behind the shock.

    python ref_sod.py <file.npy>

Line 1: field L1 total. Line 2: rho L1 by region: fan, tail..contact, contact +- 32 cells, contact..shock, shock +- 32 cells.
Line 3: in contact..shock: rms of the cell-to-cell high-pass of ln(P / rho^gamma) (frozen entropy noise), of rho, v, P.
"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("c", __file__.rsplit("/", 2)[0] + "/compare_1d.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
path = sys.argv[1]
rec, mean = c.ours(path, "sod")
ex = c.Exact()
t = c.l1(rec, ex, "sod")
from luna.hydro import exact_riemann as er

WL, WR, x0, _ = er.TORO[1]
w = er.waves(WL, WR, 1.4)
T = 0.25
head, tail = x0 + T * np.array(w["left"])
con = x0 + T * w["u"]
sh = x0 + T * np.array(w["right"]).ravel()[-1]
d = np.load(path)
gen, cen, V, W = d[:, 0], d[:, 1], d[:, 2], d[:, 3:6].T
ic, ish = np.searchsorted(cen, con), np.searchsorted(cen, sh)
xa, xb = cen[ic - 32], cen[min(ic + 32, len(cen) - 1)]
xc, xd = cen[ish - 32], cen[min(ish + 32, len(cen) - 1)]
regions = {"fan": (head, tail), "tail-c": (tail, xa), "contact": (xa, xb), "c-shock": (xb, xc), "shock": (xc, xd)}
parts = []
for name, (lo, hi) in regions.items():
    e = c.l1(rec, ex, "sod", (lo, hi))
    parts.append(f"{name} {e[0]:.2e}/{e[1]:.2e}/{e[2]:.2e}")
print(f"   field-L1 {t[0]:.4e} {t[1]:.4e} {t[2]:.4e} | " + " ".join(parts))
i0, i1 = ic + 256 if ic + 256 < ish - 256 else ic + 32, ish - 256 if ish - 256 > ic + 256 else ish - 32
s = np.log(W[2, i0:i1] / W[0, i0:i1] ** 1.4)
hp = lambda f: f[1:-1] - 0.5 * (f[2:] + f[:-2])
print(f"   hp-rms entropy {hp(s).std():.3e} rho {hp(W[0, i0:i1]).std():.3e} v {hp(W[1, i0:i1]).std():.3e} P {hp(W[2, i0:i1]).std():.3e}; "
      f"std entropy {s.std():.3e} v {W[1, i0:i1].std():.3e} P {W[2, i0:i1].std():.3e}")
