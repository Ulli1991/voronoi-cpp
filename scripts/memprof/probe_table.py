#!/usr/bin/env python3
"""Capacity against used from the probe lines, per run: probe_table.py run.out ..."""
import re, sys
for f in sys.argv[1:]:
    rows = []
    for line in open(f, errors='replace'):
        if ' probe: ' not in line: continue
        rows.append({k: int(v) for k, v in re.findall(r'(\w+)=(-?\d+)', line)})
    if not rows: continue
    n = rows[0]['n']
    print(f'{f}: lines {len(rows)} n={n}')
    for key, cap in [('tets','tets_cap'),('faces','area_cap'),('ring_live','pool_use'),('ring_used','pool_use'),('list','list_cap'),('touched','touched_cap'),('work_max','work_cap'),('dirty_max','tets_cap'),('free',None)]:
        v = [r[key] for r in rows[1:] or rows]
        c = [r[cap] for r in rows] if cap else [0]
        print(f'  {key:10s} first {rows[0][key]/n:8.3f} last {rows[-1][key]/n:8.3f} max {max(v)/n:8.3f} /cell; cap first {c[0]/n:8.3f} last {c[-1]/n:8.3f}; max used/cap {max(v)/max(c[-1],1):.3f}')
    print(f"  spare first {rows[0]['pool_spare']/n:.2f} last {rows[-1]['pool_spare']/n:.2f} max {max(r['pool_spare'] for r in rows)/n:.2f}; use max {max(r['pool_use'] for r in rows)/n:.2f}; touched overflow lines {sum(r['touched']<0 for r in rows)}; compaction lines {sum(b['ring_used']<a['ring_used'] for a,b in zip(rows,rows[1:]))}")
