"""Compares compute voronoi/atom (voro++, columns of a LAMMPS dump) with lammps_voronoi's per-atom output.

Usage: python3 compare.py <lammps dump: id x y z vol faces surface> <lammps_voronoi .bin>
The .bin holds 7 doubles per atom in id order: volume, faces, faces with area > 0, > 1e-12, > 1e-6, > 1e-3
(times (V/N)^(2/3)), surface.
"""

import sys

import numpy as np


def read_dump(path):
    with open(path) as f:
        for _ in range(3):
            f.readline()
        n = int(f.readline())
        f.readline()
        sides = [float(b) - float(a) for a, b in (f.readline().split() for _ in range(3))]
        f.readline()
        rows = np.loadtxt(f, max_rows=n)
    rows = rows[np.argsort(rows[:, 0])]
    return rows, np.prod(sides)


def main():
    lmp, box_volume = read_dump(sys.argv[1])
    ours = np.fromfile(sys.argv[2]).reshape(-1, 7)
    n = len(lmp)
    assert len(ours) == n
    v_l, f_l, s_l = lmp[:, 4], lmp[:, 5].astype(int), lmp[:, 6]
    v_o, s_o = ours[:, 0], ours[:, 6]
    rel = np.abs(v_o - v_l) / v_l
    print(f"atoms {n}")
    print(f"sum of volumes / box: voro++ {v_l.sum() / box_volume - 1:+.3e}, voronoi-cpp {v_o.sum() / box_volume - 1:+.3e}")
    print(f"volume rel diff: max {rel.max():.3e} median {np.median(rel):.3e} rms {np.sqrt(np.mean(rel**2)):.3e}")
    srel = np.abs(s_o - s_l) / s_l
    print(f"surface rel diff: max {srel.max():.3e} median {np.median(srel):.3e}")
    print(f"voro++ faces: mean {f_l.mean():.4f} min {f_l.min()} max {f_l.max()}")
    names = ["all (Delaunay degree)", "area > 0", "area > 1e-12 a", "area > 1e-6 a", "area > 1e-3 a"]
    for k, name in enumerate(names):
        f_o = ours[:, 1 + k].astype(int)
        d = f_o - f_l
        vals, counts = np.unique(d, return_counts=True)
        spread = ", ".join(f"{v:+d}: {c}" for v, c in zip(vals, counts) if c > 0)
        print(f"voronoi-cpp faces {name}: mean {f_o.mean():.4f}; equal to voro++ {np.mean(d == 0) * 100:.3f} %; "
              f"diff histogram {spread}")
    vals, counts = np.unique(f_l, return_counts=True)
    print("voro++ face-count histogram:", ", ".join(f"{v}: {c}" for v, c in zip(vals, counts)))
    vals, counts = np.unique(ours[:, 1].astype(int), return_counts=True)
    print("voronoi-cpp all-faces histogram:", ", ".join(f"{v}: {c}" for v, c in zip(vals, counts)))
    vals, counts = np.unique(ours[:, 2].astype(int), return_counts=True)
    print("voronoi-cpp area>0 histogram:", ", ".join(f"{v}: {c}" for v, c in zip(vals, counts)))


if __name__ == "__main__":
    main()
