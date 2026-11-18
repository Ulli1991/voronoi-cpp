"""Kernel timeline of one step from an Nsight Systems sqlite export (research_notes/profile_2026-11-18.md).

    python3 profile_nsys.py <nsys sqlite> <cells> <step mode> [--steps a:b]

Kernels are named by the innermost NVTX range open on the launching thread when the launch was issued (the Kokkos label from
scripts/kp_profile.cpp). Steps:
  voronoi  the bench's phase ranges sN_update and sN_cells (one step = both)
  luna     a step starts at each launch whose label matches LUNA_START (the time-step reduction; a window holds one full cycle)
Per step (median over the chosen steps): kernel time, wall from first launch to last kernel end, GPU idle inside it, launches,
memcpy and memset counts and time, and the CUDA API calls issued in the window (synchronisations, allocations).
"""
import re
import sqlite3
import statistics
import sys
from collections import defaultdict

LUNA_START = re.compile(r"hydro::(face_step|cell_step|luna_step)")


def main():
    path, cells, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    lo, hi = 2, 10**9
    if "--steps" in sys.argv:
        a, b = sys.argv[sys.argv.index("--steps") + 1].split(":")
        lo, hi = int(a), int(b)
    c = sqlite3.connect(path)
    s = dict(c.execute("select id, value from StringIds"))
    nv = [(st, en, t if t is not None else s.get(tid, ""), g)
          for st, en, t, tid, g in c.execute("select start, end, text, textId, globalTid from NVTX_EVENTS where end is not null")]
    rt = c.execute("select start, end, correlationId, nameId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
    kern = c.execute("select start, end, correlationId, demangledName, registersPerThread from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    mcpy = c.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall() if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else []
    mset = c.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMSET").fetchall() if "CUPTI_ACTIVITY_KIND_MEMSET" in tables else []

    # innermost range per runtime call, per thread: ranges sorted by start, a stack sweep
    by_tid = defaultdict(list)
    for r in nv:
        by_tid[r[3]].append(r)
    label_of_corr = {}
    rt_sorted = sorted(rt)
    for tid in {r[4] for r in rt_sorted}:
        ranges = sorted(by_tid.get(tid, []), key=lambda r: (r[0], -r[1]))
        stack, i = [], 0
        for st, en, corr, name_id, g in (r for r in rt_sorted if r[4] == tid):
            while i < len(ranges) and ranges[i][0] <= st:
                stack.append(ranges[i])
                i += 1
            stack = [r for r in stack if r[1] >= st]
            label_of_corr[corr] = [r[2] for r in stack]
    api_name = {corr: s.get(nid, "") for _, _, corr, nid, _ in rt}

    def label(corr, demangled):
        chain = label_of_corr.get(corr, [])
        inner = [x for x in chain if not re.fullmatch(r"s\d+_(update|cells)|start|start_cells|list|clip|start_once", x)]
        return inner[-1] if inner else "(no label) " + s.get(demangled, "")[:60]

    ks = sorted((st, en, label(corr, dm), reg, corr) for st, en, corr, dm, reg in kern)
    # step windows
    windows = []
    if mode == "voronoi":
        ph = defaultdict(list)
        for st, en, t, g in nv:
            m = re.fullmatch(r"s(\d+)_(update|cells)", t)
            if m:
                ph[int(m.group(1))].append((st, en))
        for k in sorted(ph):
            windows.append((k, min(a for a, _ in ph[k]), max(b for _, b in ph[k])))
    elif mode in ("list", "clip"):  # each repeat of the bench rebuild phase
        for st, en, t, g in sorted(nv):
            if t == mode:
                windows.append((len(windows) + 1, st, en))
    else:
        starts = [k[0] for k in ks if LUNA_START.search(k[2])]
        first = []
        for t in starts:  # one start per step: the first matching launch after a gap of > 1 ms
            if not first or t - first[-1] > 1e6:
                first.append(t)
        for j in range(len(first) - 1):
            windows.append((j + 1, first[j], first[j + 1]))
    windows = [w for w in windows if lo <= w[0] <= hi]
    rows = defaultdict(lambda: defaultdict(list))
    summ = defaultdict(list)
    for k, a, b in windows:
        inside = [x for x in ks if a <= x[0] < b]
        if not inside:
            continue
        per = defaultdict(lambda: [0.0, 0])
        for st, en, lab, reg, corr in inside:
            per[lab][0] += (en - st) / 1e6
            per[lab][1] += 1
        for lab, (ms, cnt) in per.items():
            rows[lab]["ms"].append(ms)
            rows[lab]["n"].append(cnt)
        # union of GPU activity (kernels, copies, sets) and idle inside [first kernel start, last kernel end]
        busy = sorted([(x[0], x[1]) for x in inside] + [(m[0], m[1]) for m in mcpy if a <= m[0] < b]
                      + [(m[0], m[1]) for m in mset if a <= m[0] < b])
        t0, t1 = inside[0][0], max(x[1] for x in inside)
        cur, union, gaps = t0, 0.0, []
        for st, en in busy:
            if st > cur:
                gaps.append(st - cur)
            union += max(0, en - max(st, cur))
            cur = max(cur, en)
        api = defaultdict(lambda: [0, 0.0])
        for st, en, corr, nid, g in rt:
            if a <= st < b:
                nm = s.get(nid, "")
                api[nm][0] += 1
                api[nm][1] += (en - st) / 1e6
        summ["kernel_ms"].append(sum((x[1] - x[0]) for x in inside) / 1e6)
        summ["wall_ms"].append((b - a) / 1e6)
        summ["gpu_span_ms"].append((t1 - t0) / 1e6)
        summ["gpu_busy_ms"].append(union / 1e6)
        summ["idle_ms"].append(sum(gaps) / 1e6)
        summ["gaps"].append(len(gaps))
        summ["gap_median_us"].append(statistics.median(gaps) / 1e3 if gaps else 0)
        summ["gaps_over_20us_ms"].append(sum(g for g in gaps if g > 2e4) / 1e6)
        summ["launches"].append(len(inside))
        summ["launches_under_10us"].append(sum(1 for x in inside if x[1] - x[0] < 1e4))
        summ["memcpy"].append(sum(1 for m in mcpy if a <= m[0] < b))
        summ["memcpy_ms"].append(sum(m[1] - m[0] for m in mcpy if a <= m[0] < b) / 1e6)
        summ["memset"].append(sum(1 for m in mset if a <= m[0] < b))
        for nm, (cnt, ms) in api.items():
            if re.search(r"Synchronize|Malloc|Free|Memcpy|Memset|LaunchKernel|EventRecord|EventSynchronize|StreamWait|HostAlloc", nm):
                summ[f"api {nm} n"].append(cnt)
                summ[f"api {nm} ms"].append(ms)
    nsteps = len(summ["wall_ms"])
    print(f"# {path}: {nsteps} steps ({windows[0][0] if windows else '-'}..{windows[-1][0] if windows else '-'}), medians per step, cells={cells}")
    for key, v in summ.items():
        v = v + [0] * (nsteps - len(v))
        print(f"step {key} = {statistics.median(v):.4g}")
    tot = statistics.median(summ["kernel_ms"]) if summ["kernel_ms"] else 1
    print("\n| kernel | ms/step | share of kernel time | launches/step | ns/cell |")
    print("|---|---|---|---|---|")
    order = sorted(rows, key=lambda l: -statistics.median(rows[l]["ms"] + [0] * (nsteps - len(rows[l]["ms"]))))
    cum = 0
    for lab in order:
        ms = rows[lab]["ms"] + [0] * (nsteps - len(rows[lab]["ms"]))
        n = rows[lab]["n"] + [0] * (nsteps - len(rows[lab]["n"]))
        m = statistics.median(ms)
        cum += m
        print(f"| {lab} | {m:.4f} | {100 * m / tot:.1f} % (cum {100 * cum / tot:.0f} %) | {statistics.median(n):g} | {m * 1e6 / cells:.3f} |")


if __name__ == "__main__":
    main()
