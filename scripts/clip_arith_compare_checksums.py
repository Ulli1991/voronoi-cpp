# Per input: whether every design's geometry, faces and lists checksums (all steps) and bad_tets/patched equal ref's.
import re, sys, collections
cur = None; data = collections.defaultdict(list)
for line in open(sys.argv[1]):
    m = re.match(r"== checksum (\S+) (\S+) (\d+)", line)
    if m: cur = (m.group(2), m.group(3), m.group(1)); continue
    if cur is None: continue
    if line.startswith("geometry_checksum"):
        data[cur].append(re.sub(r" cells_checksum=\d+", "", line.strip()))
    elif line.startswith("start:"):
        data[cur].append(" ".join(re.findall(r"(?:bad_tets|patched_cells|tets|exact)=\d+", line)))
    elif line.startswith("check") or line.startswith("cells"):
        data[cur].append(line.strip())
for (kind, n, d), v in sorted(data.items()):
    if d == "ref": continue
    ref = data.get((kind, n, "ref"))
    print(kind, n, d, "identical" if ref == v and v else "DIFFERENT", len(v), "lines")
