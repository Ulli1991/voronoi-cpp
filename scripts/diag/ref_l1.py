"""Field L1 of a hydro_1d .npy against a fine reference, by the norm of scripts/compare_1d.py, with any domain and region.

    python ref_l1.py <problem of the reference> <file.npy> <domain a> <domain b> <refs dir> [region lo hi] ...

Example: ref_l1.py shu-osher wide.npy -15 5 refs -5 5 0 5   prints field and cell-mean L1 of rho v P on [-5,5] and [0,5]
(normalised by the region's length here, unlike compare_1d, which normalises by the domain).
"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("c", __file__.rsplit("/", 2)[0] + "/compare_1d.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

problem, path, a, b, refs = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
regions = [float(x) for x in sys.argv[6:]]
regions = list(zip(regions[::2], regions[1::2])) or [(a, b)]
name = "diag"
c.DOMAIN[name] = (a, b)
c.BOUNDARY[name] = c.BOUNDARY[problem]
rec, mean = c.ours(path, name)
ref = c.Reference(f"{refs}/ref_{problem}.npz")
for lo, hi in regions:
    c.DOMAIN[name] = (lo, hi)
    r = c.l1(rec, ref, name, (lo, hi))
    m = c.l1(mean, ref, name, (lo, hi))
    print(f"[{lo:g},{hi:g}] field {r[0]:.4e} {r[1]:.4e} {r[2]:.4e}  mean {m[0]:.4e} {m[1]:.4e} {m[2]:.4e}")
