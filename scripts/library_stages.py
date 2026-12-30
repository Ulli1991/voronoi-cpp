#!/usr/bin/env python3
"""Stage tables of the library benchmark (docs/library_benchmark.md, "Stages") from the staged runs.

    python3 scripts/library_stages.py [results/stages-*.jsonl ...] > tables.md

A staged record has "staged": true, "stage_s" (prepare, transfer_in, search, cells, relaunch, exact, faces,
transfer_out, other: seconds that sum to "seconds") and "stage_detail_s" (the parts, code-specific). Per code,
variant, input and size the tables give the median of each stage over the staged runs, in ns per input cell, next to
the median total of the plain (unstaged) runs of the same job. Basselin et al.'s own pass timers ("own_timers_s")
give the cell-kernel-only rates of the note on their Fig. 10.
"""
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

STAGES = ["prepare", "transfer_in", "search", "cells", "relaunch", "exact", "faces", "transfer_out", "other"]
HEAD = ["prep", "in", "search", "cells", "relaunch", "exact", "faces", "out", "other"]
INPUTS = ["jittered", "bluenoise", "uniform", "clustered", "halo"]

# Rows shown, in order: (library prefix, variant prefix, label).
ROWS = [
    ("voronoi-cpp", "warp clipping rebuild (cell list", "voronoi-cpp warp rebuild"),
    ("voronoi-cpp", "warp clipping rebuild, host to host, volumes", "voronoi-cpp warp rebuild, host, vol+cen"),
    ("voronoi-cpp", "warp clipping rebuild, host to host (copy", "voronoi-cpp warp rebuild, host, all faces"),
    ("voronoi-cpp", "exact start", "voronoi-cpp exact start"),
    ("Basselin", "VoroAlgo", "Basselin et al."),
    ("VoroGPU", "kNN", "VoroGPU (Ray et al.)"),
    ("Liu", "tet-centric", "Liu et al. tet-centric"),
    ("Liu", "cell-centric", "Liu et al. cell-centric"),
    ("peclet-voro", "cold build", "peclet-voro"),
    ("gDel3D", "Delaunay + faces", "gDel3D + faces (ours)"),
    ("Paragram", "voronoi_diagram + faces", "Paragram + faces (ours)"),
    ("votess", "tesellate + faces", "votess + faces (ours)"),
    ("voro++", "multithreaded", "voro++ (multithreaded)"),
    ("CGAL", "Delaunay + faces", "CGAL parallel + faces (ours)"),
    ("geogram", "PeriodicDelaunay3d + Voronoi", "geogram periodic + cells"),
]


def load(paths):
    plain, staged = defaultdict(list), defaultdict(list)
    for path in paths:
        for line in open(path):
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            if "seconds" not in r:
                continue
            key = (r["library"], r["variant"], r["input"], r["n"], r["device"])
            (staged if r.get("staged") else plain)[key].append(r)
    return plain, staged


def row_of(library, variant):
    for i, (lib, var, label) in enumerate(ROWS):
        if library.startswith(lib) and variant.startswith(var):
            return i, label
    return None, None


def ns(seconds, n):
    return seconds * 1e9 / n


def consistent(cells, staged_total):
    """Every stage non-negative and none longer than the staged run (gDel3D's own timers fail this: init reads
    1.4e5 s and star splaying 1.9 s in runs of 0.5 s)."""
    return all(-1e-6 <= c <= staged_total * 1.01 for c in cells)


def table(plain, staged, device_prefix, n_of_input):
    """Markdown rows: code, input, total (plain), then the stage medians, ns per input cell."""
    out = ["| code | input | n | total | M cells/s | " + " | ".join(HEAD) + " | staged total |",
           "|---|---|---|---|---|" + "---|" * len(HEAD) + "---|"]
    rows = []
    for key, runs in staged.items():
        library, variant, inp, n, device = key
        if not device.startswith(device_prefix) or n_of_input(inp) != n:
            continue
        i, label = row_of(library, variant)
        if i is None:
            continue
        total = statistics.median(r["seconds"] for r in plain.get(key, runs))
        cells = [statistics.median(r["stage_s"][s] for r in runs) for s in STAGES]
        staged_total = statistics.median(r["seconds"] for r in runs)
        rows.append((i, INPUTS.index(inp) if inp in INPUTS else 9, label, inp, n, total, cells, staged_total))
    for i, _, label, inp, n, total, cells, staged_total in sorted(rows):
        stage = " | ".join("" if abs(ns(c, n)) < 0.05 else f"{ns(c, n):.1f}" for c in cells)
        if not consistent(cells, staged_total):
            stage = "own timers inconsistent (see below)" + " |" * (len(HEAD) - 1)
        out.append(f"| {label} | {inp} | {n} | {ns(total, n):.1f} | {n / total / 1e6:.2f} | {stage} | "
                   f"{ns(staged_total, n):.1f} |")
    return "\n".join(out)


def basselin(plain, staged, sm_clock):
    """Basselin et al.: own pass timers per input and size, and the rates of the cell kernel alone."""
    v100 = 80 * 1530.0  # SMs x boost MHz
    a100 = 108 * sm_clock
    out = ["| input | n | padded | kNN 1st | cells 1st | kNN+cells later | host to host | cell kernel only | "
           "kNN + cell kernel | all device passes | cell kernel only, scaled to V100 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, runs in sorted(staged.items(), key=lambda kv: (kv[0][3], INPUTS.index(kv[0][2]))):
        library, variant, inp, n, device = key
        if not library.startswith("Basselin"):
            continue
        own = [r["own_timers_s"] for r in runs if "own_timers_s" in r]
        if not own:
            continue
        med = {k: statistics.median(o[k] for o in own) for k in own[0]}
        m = runs[0]["padded_points"]
        later = med["knn_all"] + med["cell_kernel_all"] - med["knn_first"] - med["cell_kernel_first"]
        total = statistics.median(r["seconds"] for r in plain.get(key, runs))
        cc = m / med["cell_kernel_first"] / 1e6
        out.append(f"| {inp} | {n} | {m} | {med['knn_first'] * 1e3:.1f} ms | {med['cell_kernel_first'] * 1e3:.1f} ms | "
                   f"{later * 1e3:.1f} ms | {n / total / 1e6:.1f} | {cc:.1f} | "
                   f"{m / (med['knn_first'] + med['cell_kernel_first']) / 1e6:.1f} | "
                   f"{n / (med['knn_all'] + med['cell_kernel_all']) / 1e6:.1f} | {cc * v100 / a100:.1f} |")
    return "\n".join(out)


def load_clock(path):
    """Median SM clock (MHz) of the samples with GPU utilisation of at least 50 %."""
    clocks = []
    for line in open(path):
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 5 and f[4].rstrip(" %").isdigit() and int(f[4].rstrip(" %")) >= 50:
            clocks.append(float(f[1].split()[0]))
    return statistics.median(clocks) if clocks else float("nan"), len(clocks)


def main(argv):
    root = Path(__file__).resolve().parent.parent / "bench" / "libraries" / "results"
    paths = argv or sorted(glob.glob(str(root / "stages-*.jsonl")))
    plain, staged = load(paths)
    clock_log = Path("/raven/u/uli/libbench-data/stages/logs/clocks-gpu.csv")
    clock, samples = load_clock(clock_log) if clock_log.exists() else (1305.0, 0)
    print(f"SM clock under load (median of {samples} samples at >= 50 % utilisation): {clock:.0f} MHz\n")
    small = lambda inp: 2097152
    large = lambda inp: 16777216 if inp == "jittered" else 8388608
    for title, prefix in (("A100", "A100"), ("CPU, 72 threads", "2x Xeon")):
        for name, size in (("2097152 (128^3)", small), ("8388608 (2^23; jittered 16777216)", large)):
            print(f"### {title}, {name}\n\n{table(plain, staged, prefix, size)}\n")
    print("### Basselin et al., own pass timers\n\n" + basselin(plain, staged, clock) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
