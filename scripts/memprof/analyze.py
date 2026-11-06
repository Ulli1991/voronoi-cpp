#!/usr/bin/env python3
"""Replay a kp_memlog log: analyze.py <run.memlog> [--n cells] [--stamps file] [--top k].
Peak per space, the live labels at the device peak (B/cell), lifetime of each label, device (driver) peak and gap, RSS peak."""
import argparse, collections, re
a = argparse.ArgumentParser()
a.add_argument('log'); a.add_argument('--n', type=int, default=0); a.add_argument('--top', type=int, default=40)
a.add_argument('--stamps'); a.add_argument('--epoch', type=float, default=0)
o = a.parse_args()
n = o.n or 1
live, cur, peak, peak_t, at_peak = {}, collections.Counter(), collections.Counter(), {}, {}
stats = collections.defaultdict(lambda: dict(allocs=0, frees=0, bytes=0, maxlive=0, live=0, first=None, last=None, lifetimes=[]))
samples, end_t, big = [], 0, []
drv_max = (0, 0); hwm = 0; rss_max = (0, 0)
for line in open(o.log, errors='replace'):
    if line.startswith('#'):
        m = re.match(r'# epoch ([\d.]+)', line)
        if m: o.epoch = float(m[1])
        continue
    f = line.split()
    if f[0] == 'S':
        if len(f) < 7: continue
        t, used, r, h = float(f[1]), int(f[2]), int(f[3]), int(f[4])
        samples.append((t, used, r, h, int(f[5]), int(f[6])))
        if used > drv_max[0]: drv_max = (used, t)
        if r > rss_max[0]: rss_max = (r, t)
        hwm = max(hwm, h); end_t = max(end_t, t)
        continue
    if f[0] not in 'AD' or len(f) < 7: continue
    op, t, space, size, ptr, used = f[0], float(f[1]), f[2], int(f[3]), f[4], int(f[5])
    label = ' '.join(f[6:]); end_t = max(end_t, t)
    if used > drv_max[0]: drv_max = (used, t)
    s = stats[(space, label)]
    if op == 'A':
        live[(space, ptr)] = (label, size, t)
        cur[space] += size
        s['allocs'] += 1; s['bytes'] = max(s['bytes'], size); s['live'] += size; s['maxlive'] = max(s['maxlive'], s['live'])
        s['first'] = s['first'] if s['first'] is not None else t
        if cur[space] > peak[space]:
            peak[space] = cur[space]; peak_t[space] = t
            if len(cur) and space != 'Host':
                at_peak[space] = None  # filled lazily below
                snapshot = collections.Counter()
                for (sp, _), (lb, sz, _) in live.items():
                    if sp == space: snapshot[lb] += sz
                at_peak[space] = snapshot
    else:
        e = live.pop((space, ptr), None)
        if e:
            cur[space] -= e[1]; s['live'] -= e[1]; s['frees'] += 1; s['last'] = t; s['lifetimes'].append(t - e[2])
print(f'# {o.log}: end t={end_t:.1f}s n={n} epoch={o.epoch}')
for sp in peak:
    print(f'peak {sp}: {peak[sp]/2**30:.3f} GiB ({peak[sp]/1e6:.0f} MB) {peak[sp]/n:.0f} B/cell at t={peak_t[sp]:.2f}; end live {cur[sp]/2**30:.3f} GiB')
print(f'driver used max: {drv_max[0]/2**30:.3f} GiB ({drv_max[0]/1e6:.0f} MB) at t={drv_max[1]:.2f}')
print(f'host RSS max sampled: {rss_max[0]/2**30:.3f} GiB at t={rss_max[1]:.2f}; VmHWM {hwm/2**30:.3f} GiB')
if samples:
    gaps = [(u - d) for t, u, r, h, d, _ in samples if u > 0 and d > 0]
    if gaps:
        gaps.sort()
        print(f'gap driver-kokkos, sampled: min {gaps[0]/2**30:.3f} median {gaps[len(gaps)//2]/2**30:.3f} max {gaps[-1]/2**30:.3f} GiB')
    print(f'last sample: driver {samples[-1][1]/2**30:.3f} kokkos {samples[-1][4]/2**30:.3f} host-kokkos {samples[-1][5]/2**30:.3f} rss {samples[-1][2]/2**30:.3f} GiB')
for sp, snap in at_peak.items():
    print(f'== live at the {sp} peak, largest first: label GiB B/cell %peak allocs frees')
    for lb, b in snap.most_common(o.top):
        s = stats[(sp, lb)]
        print(f'{lb:32s} {b/2**30:7.3f} {b/n:8.1f} {100*b/peak[sp]:5.1f} {s["allocs"]:6d} {s["frees"]:6d}')
print('== every label, by largest single live total: space label maxlive_GiB B/cell allocs frees first last median_life_s')
rows = sorted(stats.items(), key=lambda kv: -kv[1]['maxlive'])
for (sp, lb), s in rows[:o.top * 2]:
    lt = sorted(s['lifetimes']); med = lt[len(lt)//2] if lt else -1
    print(f'{sp[:6]:6s} {lb:32s} {s["maxlive"]/2**30:7.3f} {s["maxlive"]/n:8.1f} {s["allocs"]:6d} {s["frees"]:6d} {s["first"] or 0:8.2f} {s["last"] or -1:8.2f} {med:8.3f}')
