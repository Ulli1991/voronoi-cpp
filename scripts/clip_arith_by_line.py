# Joins the sass view (metrics per address) with the cuda,sass view (address -> file:line); sums per line.
import csv, sys, collections
srcsass, sass = sys.argv[1], sys.argv[2]
where = {}
f = l = None
for row in csv.reader(open(srcsass)):
    if not row: continue
    if row[0] == "File Path": f = row[1].split("/")[-1]; continue
    if row[0] in ("Function Name", "Line No"): continue
    if row[0]: l = int(row[0]) if row[0].isdigit() else l
    if len(row) > 2 and row[2].startswith("0x"): where[row[2]] = (f, l, row[3].strip())
rows = list(csv.reader(open(sass)))
hdr = next(r for r in rows if r and r[0] == "Address")
ii, si = hdr.index("Instructions Executed"), hdr.index("Warp Stall Sampling (All Samples)")
per = collections.defaultdict(lambda: [0, 0]); tot = [0, 0]; ops = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    if not r or not r[0].startswith("0x"): continue
    k = where.get(r[0], ("?", 0, "")); v = (int(r[ii] or 0), int(r[si] or 0))
    per[k[:2]][0] += v[0]; per[k[:2]][1] += v[1]; tot[0] += v[0]; tot[1] += v[1]
    op = r[1].split()[0] if r[1].split() else "?"
    if op.startswith("@"): op = r[1].split()[1]
    ops[k[:2]][op.split(".")[0]] += v[0]
print("total inst", tot[0], "samples", tot[1])
for k, v in sorted(per.items(), key=lambda kv: -kv[1][0])[:int(sys.argv[3]) if len(sys.argv) > 3 else 60]:
    print(f"{k[0]}:{k[1]} inst={v[0]} ({100*v[0]/tot[0]:.1f}%) stall={100*v[1]/tot[1]:.1f}% ops={dict(ops[k].most_common(4))}")
