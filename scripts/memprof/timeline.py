#!/usr/bin/env python3
"""Live device bytes at each large event and the labels that change it: timeline.py run.memlog n [min_MiB]."""
import sys
n = int(sys.argv[2]); floor = float(sys.argv[3]) if len(sys.argv) > 3 else 100
live = {}; cur = 0; peak_since = 0; last = None
for line in open(sys.argv[1], errors='replace'):
    f = line.split()
    if not f or f[0] not in 'AD' or len(f) < 7 or f[2] != 'Cuda': continue
    op, t, size, ptr, used, label = f[0], float(f[1]), int(f[3]), f[4], int(f[5]), ' '.join(f[6:])
    if op == 'A': live[ptr] = size; cur += size
    else: cur -= live.pop(ptr, 0)
    if size >= floor * 2**20:
        print(f'{t:8.2f} {op} {label:26s} {size/2**30:7.3f} GiB  kokkos {cur/2**30:7.3f} GiB {cur/n:7.0f} B/cell  driver {used/2**30:7.3f}')
