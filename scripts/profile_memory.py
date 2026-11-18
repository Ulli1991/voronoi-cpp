"""Device allocations from the allocation log of scripts/kp_profile.cpp (research_notes/profile_2026-11-18.md).

    python3 profile_memory.py <kp log> <cells> [--mark REGEX]

--mark: a kernel label that starts each step (its first launch after a gap of > 1 ms of no such launch); the log is cut there
into segments: before the first mark (start), then one segment per step. Printed: the peak of the whole run and of each
segment, with the time it occurs (the kernel launched last before it); per label: allocations, freed, the largest live
bytes of that label, bytes live at the run's peak and at the steady (step) peak, live at the end, median lifetime.
"""
import re
import statistics
import sys
from collections import defaultdict


def main():
    path, cells = sys.argv[1], int(sys.argv[2])
    mark = re.compile(sys.argv[sys.argv.index("--mark") + 1]) if "--mark" in sys.argv else None
    events = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            events.append(p)
    live = {}  # ptr -> (label, bytes, t)
    by_label = defaultdict(int)
    cur = peak = 0
    peak_t, peak_after, peak_live = 0.0, "", {}
    last_kernel = ""
    stats = defaultdict(lambda: {"alloc": 0, "free": 0, "max": 0, "life": [], "first": None, "seg_allocs": defaultdict(int)})
    seg, seg_start, last_mark = 0, [0.0], -1e18
    seg_peak = defaultdict(lambda: [0, 0.0, "", {}])
    for p in events:
        kind, t = p[0], float(p[1]) if len(p) > 1 and p[0] != "END" else 0.0
        if kind == "K":
            last_kernel = p[3]
            if mark and mark.search(p[3]):
                if t - last_mark > 1e3:
                    seg += 1
                    seg_start.append(t)
                last_mark = t
        elif kind in ("A", "D") and p[2] in ("Cuda", "CudaUVM"):
            size, ptr, lab = int(p[3]), p[4], p[5]
            if kind == "A":
                live[ptr] = (lab, size, t)
                by_label[lab] += size
                cur += size
                s = stats[lab]
                s["alloc"] += 1
                s["seg_allocs"][seg] += 1
                s["first"] = t if s["first"] is None else s["first"]
                s["max"] = max(s["max"], by_label[lab])
                if cur > peak:
                    peak, peak_t, peak_after = cur, t, last_kernel
                    peak_live = dict(by_label)
                sp = seg_peak[seg]
                if cur > sp[0]:
                    sp[0], sp[1], sp[2], sp[3] = cur, t, last_kernel, dict(by_label)
            elif ptr in live:
                lab0, size0, t0 = live.pop(ptr)
                by_label[lab0] -= size0
                cur -= size0
                stats[lab0]["free"] += 1
                stats[lab0]["life"].append((t - t0) / 1e3)
    steps = list(range(1, seg + 1))
    step_ms = [(seg_start[i + 1] - seg_start[i]) / 1e3 for i in range(1, len(seg_start) - 1)]
    print(f"# {path}, cells={cells}, segments={seg} (0 = before the first step), median step {statistics.median(step_ms) if step_ms else 0:.3g} ms (host clock)")
    print(f"run peak: {peak / cells:.1f} B/cell ({peak / 1e9:.3f} GB) at t={peak_t / 1e6:.3f} s, after kernel '{peak_after}'")
    for k in sorted(seg_peak):
        v = seg_peak[k]
        print(f"segment {k} peak: {v[0] / cells:.1f} B/cell at t={v[1] / 1e6:.3f} s after '{v[2]}'")
    # the steady peak: the largest step-segment peak beyond the first two steps
    later = [k for k in seg_peak if k >= 2]
    sk = max(later, key=lambda k: seg_peak[k][0]) if later else max(seg_peak, key=lambda k: seg_peak[k][0])
    steady = seg_peak[sk][3]
    print(f"steady peak (segment {sk}): {seg_peak[sk][0] / cells:.1f} B/cell after '{seg_peak[sk][2]}'")
    print(f"live at end: {cur / cells:.1f} B/cell")
    print("\n| label | allocations | in steps per step | freed | largest live B/cell | at run peak B/cell | at steady peak B/cell | live at end B/cell | median life ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    labels = sorted(stats, key=lambda l: -max(steady.get(l, 0), peak_live.get(l, 0), stats[l]["max"] * 0.5))
    nsteps = max(1, len([k for k in steps if k >= 1]))
    for lab in labels:
        s = stats[lab]
        if s["max"] < cells * 0.05:  # under 0.05 B/cell: left out
            continue
        per_step = sum(v for k, v in s["seg_allocs"].items() if k >= 1) / nsteps
        life = statistics.median(s["life"]) if s["life"] else float("inf")
        print(f"| {lab} | {s['alloc']} | {per_step:.2g} | {s['free']} | {s['max'] / cells:.1f} | {peak_live.get(lab, 0) / cells:.1f} | "
              f"{steady.get(lab, 0) / cells:.1f} | {by_label.get(lab, 0) / cells:.1f} | {life:.3g} |")
    small = sum(v for l, v in steady.items() if stats[l]["max"] < cells * 0.05)
    print(f"| (labels under 0.05 B/cell each) | | | | | | {small / cells:.2f} | | |")


if __name__ == "__main__":
    main()
