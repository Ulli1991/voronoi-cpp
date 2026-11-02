"""Precision study: final Sedov snapshots of the variants against the reference run, more digits.

    python scripts/precision_compare.py <reference dir> <label>=<dir> ...

Per run: L1 errors against the analytic solution (as hydro_sedov_compare.py, 6 digits),
shock radius, and cell by cell against the reference (same particle ids): volume-weighted
L1 of the differences of rho and P relative to the reference's L1 error, and the largest
relative cell difference of rho and P. Needs LUNA's environment (h5py, luna.hydro.exact_sedov).
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hydro_sedov_compare as hc  # noqa: E402


def final(root):
    d = sorted(glob.glob(os.path.join(root, "snapdir_*")))[-1]
    return hc.load(sorted(glob.glob(os.path.join(d, "*.hdf5")))[0])


def metrics(s):
    rb, rho_b = hc.profile(s, s["rho"])
    R = rb[int(np.argmax(rho_b))]
    rho_a, vr_a, P_a, Ra = hc.exact_sedov.solution(s["r"], s["time"], hc.E0, hc.RHO0, hc.GAMMA)
    inside = s["r"] < 1.5 * Ra
    w = s["vol"][inside] / s["vol"][inside].sum()
    return (R / Ra, (w * np.abs(s["rho"] - rho_a)[inside]).sum() / hc.RHO0,
            (w * np.abs(s["vr"] - vr_a)[inside]).sum() / vr_a.max(), (w * np.abs(s["P"] - P_a)[inside]).sum() / P_a.max())


ref = final(sys.argv[1])
mr = metrics(ref)
print(f"reference: R/Ra={mr[0]:.5f} L1rho={mr[1]:.6f} L1vr={mr[2]:.6f} L1P={mr[3]:.6f}")
for arg in sys.argv[2:]:
    label, root = arg.split("=", 1)
    s = final(root)
    m = metrics(s)
    line = f"{label}: R/Ra={m[0]:.5f} L1rho={m[1]:.6f} L1vr={m[2]:.6f} L1P={m[3]:.6f}"
    if s["n"] == ref["n"] and "luna" not in label:
        w = ref["vol"] / ref["vol"].sum()
        drho = (w * np.abs(s["rho"] - ref["rho"])).sum() / hc.RHO0
        dP = (w * np.abs(s["P"] - ref["P"])).sum() / ref["P"].max()
        line += (f"  vs_ref: L1drho/rho0={drho:.3e} L1dP/Pmax={dP:.3e}"
                 f" max_rel_drho={np.max(np.abs(s['rho'] / ref['rho'] - 1)):.3e}"
                 f" max_rel_dP={np.max(np.abs(s['P'] / ref['P'] - 1)):.3e}")
    print(line)
