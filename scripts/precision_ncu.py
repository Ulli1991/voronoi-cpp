"""Precision study: summarise ncu --csv --page raw files of hydro_sedov (scripts/precision_a100.sh ncu).

    python3 scripts/precision_ncu.py <cells> <file.csv> ...

Per hydro kernel (median over the profiled launches): time, DRAM bytes read + written per cell,
achieved DRAM GB/s, L2 bytes per cell, FP64 instructions per cell, active warps (% of peak),
long-scoreboard stall share.
"""
import csv
import statistics
import sys

KERNELS = ["gradients_packed", "gradients()", "advance_packed", "advance<", "pack_faces", "time_step", "point_velocities"]

n = float(sys.argv[1])
for path in sys.argv[2:]:
    lines = [l for l in open(path) if l.startswith('"')]
    rows = list(csv.reader(lines))
    head, units, data = rows[0], rows[1], rows[2:]
    col = {h: i for i, h in enumerate(head)}
    groups = {}
    for r in data:
        name = r[col["Kernel Name"]]
        kind = None
        for k in KERNELS:
            if k in name:
                kind = k
                break
        if kind is None:
            continue
        if kind in ("advance_packed", "advance<"):
            kind = "fluxes" if "parallel_reduce" in name.lower() or "ParallelReduce" in name else "update"
        if kind.startswith("gradients"):
            kind = "gradients"
        groups.setdefault(kind, []).append(r)

    def med(rs, metric):
        return statistics.median(float(r[col[metric]].replace(",", "")) for r in rs)

    print(f"== {path}")
    for kind, rs in groups.items():
        t = med(rs, "gpu__time_duration.sum")  # ns (unit row says)
        unit = units[col["gpu__time_duration.sum"]]
        t_s = t * {"nsecond": 1e-9, "ns": 1e-9, "usecond": 1e-6, "us": 1e-6, "msecond": 1e-3, "ms": 1e-3, "second": 1, "s": 1}[unit]
        def nbytes(m):
            u = units[col[m]]
            return med(rs, m) * {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9}[u]
        dram = nbytes("dram__bytes_read.sum") + nbytes("dram__bytes_write.sum")
        l2 = nbytes("lts__t_bytes.sum")
        fp64 = med(rs, "sm__inst_executed_pipe_fp64.sum")
        warps = med(rs, "sm__warps_active.avg.pct_of_peak_sustained_active")
        ls = med(rs, "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct")
        print(f"  {kind:16s} n={len(rs):3d} t={t_s * 1e3:7.3f} ms  DRAM {dram / n:7.1f} B/cell {dram / t_s / 1e9:6.1f} GB/s"
              f"  L2 {l2 / n:7.1f} B/cell {l2 / t_s / 1e9:6.1f} GB/s  fp64 {fp64 / n:6.1f}/cell"
              f"  warps {warps:5.1f}%  long_scoreboard {ls:5.1f}%")
