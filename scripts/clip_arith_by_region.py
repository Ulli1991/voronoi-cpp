# Sums the per-line instruction counts of clip_arith_by_line.py's join into regions of warp_ref.hpp (main's line numbers).
import csv, sys, collections
srcsass, sass, cells = sys.argv[1], sys.argv[2], float(sys.argv[3])
regions = [(1, 125, "helpers in warp.hpp"), (126, 170, "start_cube"), (171, 196, "clip: side test, ballot, radius"),
           (197, 221, "clip: crossings"), (222, 231, "clip: counts"), (232, 262, "clip: new vertices"),
           (263, 279, "clip: adjacency, slots, radius max"), (280, 300, "sort"), (401, 423, "build setup"),
           (424, 475, "flush (sort, broadcast, 2R)"), (476, 586, "walk"), (587, 605, "certify"),
           (606, 684, "face walk"), (685, 787, "sums and outputs")]
where = {}; f = l = None
for row in csv.reader(open(srcsass)):
    if not row: continue
    if row[0] == "File Path": f = row[1].split("/")[-1]; continue
    if row[0] in ("Function Name", "Line No"): continue
    if row[0].isdigit(): l = int(row[0])
    if len(row) > 2 and row[2].startswith("0x"): where[row[2]] = (f, l)
rows = list(csv.reader(open(sass)))
hdr = next(r for r in rows if r and r[0] == "Address")
ii, si = hdr.index("Instructions Executed"), hdr.index("Warp Stall Sampling (All Samples)")
per = collections.Counter(); st = collections.Counter(); tot = [0, 0]
for r in rows:
    if not r or not r[0].startswith("0x"): continue
    f, l = where.get(r[0], ("?", 0)); i, s = int(r[ii] or 0), int(r[si] or 0)
    name = f
    if f == "shell_voronoi_warp.hpp":
        name = next((n for a, b, n in regions if a <= l <= b), f"warp other {l}")
    per[name] += i; st[name] += s; tot[0] += i; tot[1] += s
print(f"total per cell: {tot[0]/cells:.0f} warp instructions")
for k, v in per.most_common():
    print(f"{k:40s} {v/cells:7.0f} per cell {100*v/tot[0]:5.1f} % inst {100*st[k]/tot[1]:5.1f} % stall samples")
