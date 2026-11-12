# Median construct_ms per (design, input) over the rounds of rate jobs; M cells/s and change against ref.
import re, sys, statistics, collections
ms = collections.defaultdict(list)
for f in sys.argv[1:]:
    cur = None
    for line in open(f):
        m = re.match(r"== rate (\S+) (\S+) (\d+)", line)
        if m: cur = (m.group(1), m.group(2), int(m.group(3))); continue
        m = re.search(r"construct_ms=([\d.]+)", line)
        if m and cur: ms[(f, cur[0], cur[1], cur[2])].append(float(m.group(1)))
kinds = ["jittered", "uniform", "clustered", "halo", "lattice", "wave"]
for f in sys.argv[1:]:
    designs = sorted({k[1] for k in ms if k[0] == f}, key=lambda d: (d != "ref", d))
    print(f)
    for d in designs:
        cells = []
        for kind in kinds:
            v = [statistics.median(ms[k]) for k in ms if k[0] == f and k[1] == d and k[2] == kind]
            r = [statistics.median(ms[k]) for k in ms if k[0] == f and k[1] == "ref" and k[2] == kind]
            if not v: cells.append("-"); continue
            n = next(k[3] for k in ms if k[0] == f and k[2] == kind)
            cells.append(f"{n/v[0]/1e3:.1f} ({100*(r[0]/v[0]-1):+.0f} %)")
        print("|", d, "|", " | ".join(cells), "|")
