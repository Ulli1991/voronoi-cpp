"""Post-shock ringing of a pure-shock (or Sod) run: mean |dv|, |dP| behind the shock, dominant wavelength in cells.

    python ring.py shock <file.npy> <steps> [--mach=m] [--t=t]    also prints steps per cell crossed by the shock
    python ring.py sod <file.npy> <steps>
"""
import sys

import numpy as np

a = dict(s[2:].split("=") for s in sys.argv[4:] if "=" in s)
problem, path, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
G = 1.4
t = float(a.get("t", 0.25))
d = np.load(path)
n = len(d)
x, V, W = d[:, 1], d[:, 2], d[:, 3:6].T
if problem == "shock":
    M = float(a.get("mach", 1.75))
    s = M * np.sqrt(G)
    sh = 0.1 + s * t
    m2 = M * M
    rho2 = (G + 1) * m2 / ((G - 1) * m2 + 2)
    p2 = (2 * G * m2 - (G - 1)) / (G + 1)
    v2 = s * (1 - 1 / rho2)
    crossed = n * s * t
    lo = 0.1 + v2 * t + 0.04  # beyond the start-up's entropy blob, moving with the gas
else:
    from luna.hydro import exact_riemann as er
    WL, WR, x0, _ = er.TORO[1]
    w = er.waves(WL, WR, G)
    sh = x0 + t * np.array(w["right"]).ravel()[-1]
    s = (sh - x0) / t
    rho2, v2, p2 = 0.26557, 0.92745, 0.30313
    crossed = n * 0.125 * 0 + n * s * t
    lo = x0 + t * w["u"] + 0.02
i1 = np.searchsorted(x, sh) - 64
i0 = np.searchsorted(x, lo)
dv, dp, dr = W[1, i0:i1] - v2, W[2, i0:i1] - p2, W[0, i0:i1] - rho2
wn = dv - dv.mean()
tail = wn[-min(len(wn), 8192):]
spec = np.abs(np.fft.rfft(tail * np.hanning(len(tail)))) ** 2
k = np.argmax(spec[1:]) + 1
print(f"steps/cell {steps/crossed:.4f} cells {i1-i0} |dv| {np.abs(dv).mean():.3e} |dP| {np.abs(dp).mean():.3e} |drho| {np.abs(dr).mean():.3e} rms v {wn.std():.3e} lambda_cells {len(tail)/k:.1f}")
