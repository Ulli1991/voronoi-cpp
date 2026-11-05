"""T(eps), GPU-seconds, for chosen configs from runs_m/matrix.json, Sod, wide Shu-Osher, WC."""
import json
import sys

import numpy as np

rows = json.load(open(sys.argv[1] + "/matrix.json"))
cfgs = ["static", "off", "z05", "z33", "tp", "tpz05", "c04", "aro"]
T = {"sod": {"rho": (3e-5, 1.2e-5, 5e-6), "v": (3e-5, 1e-5), "P": (1.3e-5, 5e-6)},
     "shu-osher-wide": {"rho": (1e-3, 1e-4), "v": (3e-4, 3e-5), "P": (1e-3, 1e-4)},
     "woodward-colella": {"rho": (5e-3, 1e-3), "v": (2e-3, 1e-3), "P": (5e-2, 2.5e-2)}}
print("| test | var | eps | " + " | ".join(cfgs) + " |")
for p, t in T.items():
    for k, name in enumerate(("rho", "v", "P")):
        for eps in t[name]:
            out = []
            for c in cfgs:
                sel = sorted((r for r in rows if r["problem"] == p and r["config"] == c and r["wall_s"] > 0), key=lambda r: r["N"])
                v = None
                for a, b in zip(sel, sel[1:]):
                    e0, e1 = a["L1"][k], b["L1"][k]
                    if (e0 - eps) * (e1 - eps) <= 0 and e0 != e1:
                        f = np.log(eps / e0) / np.log(e1 / e0)
                        v = float(np.exp(np.log(a["wall_s"]) + f * (np.log(b["wall_s"]) - np.log(a["wall_s"]))))
                        break
                out.append("-" if v is None else f"{v:.3g}")
            print(f"| {p} | {name} | {eps:g} | " + " | ".join(out) + " |")
