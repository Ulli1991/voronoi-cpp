"""Reads runs_m/matrix.json: on/off tables by problem, local orders, cost W and T to target errors.

    python tables.py <runs dir> [configs...]
"""
import json
import sys

import numpy as np

rows = json.load(open(sys.argv[1] + "/matrix.json"))
cfgs = sys.argv[2:] or ["static", "off", "z02", "z05", "z10", "z33", "z100", "n05", "cw33", "cw10", "tp", "tpz05", "c04", "c04z05", "c04tp", "aro", "aroz05", "arotp", "arotpz05"]
probs = sorted({r["problem"] for r in rows})
idx = {(r["problem"], r["N"], r["config"]): r for r in rows}
for p in probs:
    ns = sorted({r["N"] for r in rows if r["problem"] == p})
    print(f"\n## {p}: L1 rho / v / P (order to the next N); 'sorts' marked *")
    print("| config | " + " | ".join(str(n) for n in ns) + " |")
    print("|---|" + "---|" * len(ns))
    for c in cfgs:
        cells = []
        for n in ns:
            r = idx.get((p, n, c))
            if not r:
                cells.append("")
                continue
            s = "/".join(f"{e:.2e}" for e in r["L1"])
            if r["sorts"]:
                s += "*"
            if r["extra"]:
                s += " w " + "/".join(r["extra"].split()[1:])
            cells.append(s)
        if any(cells):
            print(f"| {c} | " + " | ".join(cells) + " |")

TARGETS = {"sod": {"rho": (3e-5, 1.2e-5, 5e-6), "v": (3e-5, 1e-5), "P": (1.3e-5, 5e-6)},
           "shu-osher-wide": {"rho": (1e-3, 1e-4), "v": (3e-4, 3e-5), "P": (1e-3, 1e-4)},
           "woodward-colella": {"rho": (5e-3, 1e-3), "v": (2e-3, 1e-3), "P": (5e-2, 2.5e-2)},
           "simple": {"rho": (1e-4, 1e-6), "v": (1e-4, 1e-6), "P": (1e-4, 1e-6)},
           "simplej": {"rho": (1e-4, 1e-6), "v": (1e-4, 1e-6), "P": (1e-4, 1e-6)}}
VARS = ("rho", "v", "P")


def at(xs, es, cs, eps):
    for i in range(len(xs) - 1):
        if (es[i] - eps) * (es[i + 1] - eps) <= 0 and es[i] != es[i + 1]:
            f = np.log(eps / es[i]) / np.log(es[i + 1] / es[i])
            return float(np.exp(np.log(cs[i]) + f * (np.log(cs[i + 1]) - np.log(cs[i]))))
    return None


print("\n## Cost to target: W cell updates, T GPU-seconds (interpolated between a config's own runs; - not bracketed)")
for p, t in TARGETS.items():
    print(f"\n### {p}\n| var | eps | " + " | ".join(cfgs) + " |")
    print("|---|---|" + "---|" * len(cfgs))
    for k, name in enumerate(VARS):
        for eps in t[name]:
            cells = []
            for c in cfgs:
                sel = sorted((r for r in rows if r["problem"] == p and r["config"] == c and r["steps"]), key=lambda r: r["N"])
                if len(sel) < 2:
                    cells.append("")
                    continue
                es = [r["L1"][k] for r in sel]
                ms = [r["N"] * (2 if p == "shu-osher-wide" else 1) * float(r["steps"]) for r in sel]
                w = at(sel, es, ms, eps)
                tt = at(sel, es, [r["wall_s"] for r in sel], eps)
                cells.append("-" if w is None else f"{w:.2g} / {tt:.2g}")
            print(f"| {name} | {eps:g} | " + " | ".join(cells) + " |")
