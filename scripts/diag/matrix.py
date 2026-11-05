"""Tables of the switch matrix (scripts/diag/matrix.sh): L1 per config, problem, N; shock and contact width.

    python matrix.py <runs dir> <log files ...>

Field L1 (compare_1d norm): simple, simplej, steep against the exact wave (cell means, diag_1d); sod exact, with shock and contact
10-90 widths in cells; woodward-colella and shu-osher-wide (on [-5, 5]) against the references; pure shocks by cell means.
Prints rows `problem N config steps rho v P [widths]` and a JSON next to the runs.
"""
import glob
import importlib.util
import json
import os
import re
import sys

import numpy as np

base = __file__.rsplit("/", 2)[0]
spec = importlib.util.spec_from_file_location("c", base + "/compare_1d.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
src = open(base + "/diag_1d.py").read().replace("\nmain()\n", "\n")
dg = {}
exec(compile(src, "diag_1d", "exec"), dg)
REF = "/raven/u/uli/voronoi-cpp/build-1d/runs/refs"
runs = sys.argv[1]
info = {}
for log in sys.argv[2:]:
    for line in open(log):
        m = re.match(r"(\S+) (\S+) N=(\d+) steps=(\d+) sorts=(\d+) wall_s=(\S+)", line)
        if m:
            info[m.group(1), m.group(2), int(m.group(3))] = (int(m.group(4)), int(m.group(5)), float(m.group(6)))
np.seterr(all="ignore")
exact = c.Exact()
refs = {p: c.Reference(f"{REF}/ref_{p}.npz") for p in ("shu-osher", "woodward-colella")}


def mean_l1(problem, path, **kw):
    d = np.load(path)
    cen, V, W = d[:, 1], d[:, 2], d[:, 3:6].T
    pts = cen[:, None] + 0.5 * V[:, None] * dg["GX"]
    E = np.stack([dg["exact"](problem, p, kw.get("t", 0.0), kw.get("amp", 0.1), 0.0, kw.get("mach", 1.75)) for p in pts.T], axis=2)
    avg = (E * dg["GW"]).sum(axis=2) / 2
    return ((np.abs(W - avg) * V).sum(axis=1) / V.sum()).tolist()


def widths(path):
    """Sod: cells between 10 and 90 % of the shock and contact jumps in rho, from the sorted cells."""
    d = np.load(path)
    x, r = d[:, 1], d[:, 3]
    sh = 0.5 + 0.25 * 1.7521557320
    con = 0.5 + 0.25 * 0.92745
    rl, rc, rs = 0.42632, 0.26557, 0.125
    i = np.searchsorted(x, sh)
    win = r[max(i - 400, 0):min(i + 400, len(r))]
    a = rs + 0.1 * (rc - rs)
    b = rs + 0.9 * (rc - rs)
    shock = int(((win > a) & (win < b)).sum())
    i = np.searchsorted(x, con)
    win = r[max(i - 400, 0):min(i + 400, len(r))]
    a = rc + 0.1 * (rl - rc)
    b = rc + 0.9 * (rl - rc)
    return shock, int(((win > a) & (win < b)).sum())


rows = []
for f in sorted(glob.glob(runs + "/*.npy")):
    m = re.match(r"(.+)_([^_]+)_(\d+)\.npy", os.path.basename(f))
    if not m:
        continue
    cfg, prob, n = m.group(1), m.group(2), int(m.group(3))
    extra = ""
    if prob == "sod":
        rec, _ = c.ours(f, "sod")
        l = c.l1(rec, exact, "sod").tolist()
        extra = "shock_contact_cells %d %d" % widths(f)
    elif prob == "woodward-colella":
        rec, _ = c.ours(f, prob)
        l = c.l1(rec, refs[prob], prob).tolist()
    elif prob == "shu-osher-wide":
        c.DOMAIN["w"] = (-15.0, 5.0)
        c.BOUNDARY["w"] = "outflow"
        rec, _ = c.ours(f, "w")
        c.DOMAIN["w"] = (-5.0, 5.0)
        l = c.l1(rec, refs["shu-osher"], "w", (-5.0, 5.0)).tolist()
        n //= 2
    elif prob in ("simple", "simplej"):
        l = mean_l1("simple", f, t=0.2)
    elif prob == "steep":
        l = mean_l1("simple", f, t=0.25)
    elif prob.startswith("shock"):
        l = mean_l1("shock", f, t=0.25, mach=float(prob[5:]))
    else:
        continue
    key = (cfg, prob, n * (2 if prob == "shu-osher-wide" else 1))
    steps, sorts, wall = info.get(key, (0, 0, 0.0))
    rows.append({"problem": prob, "N": n, "config": cfg, "steps": steps, "sorts": sorts, "wall_s": wall, "L1": l, "extra": extra})
rows.sort(key=lambda r: (r["problem"], r["N"], r["config"]))
for r in rows:
    print(f"{r['problem']:18s} {r['N']:7d} {r['config']:9s} {r['steps']:8d} {r['sorts']:2d} {r['wall_s']:8.2f}  " + " ".join(f"{e:.3e}" for e in r["L1"]) + "  " + r["extra"])
json.dump(rows, open(runs + "/matrix.json", "w"))
