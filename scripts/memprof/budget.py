#!/usr/bin/env python3
"""The B/cell budget of the note. cur: measured at the 256^3 two-pass peak (job 31949318). The levels are ESTIMATES:
A trim (no change of arithmetic), B = A + every FP32 form, C = no rings, no stored faces, geometry on the fly."""
GPU = 42405e6; GAP = 1574e6; budget = GPU - GAP
T, TC, F, R = 6.955, 7.824, 7.955, 41.73   # used tets, capacity, faces, ring entries per cell
TA = T * 1.03125                           # 1/32 margin; highest seen 7.009
rows = [  # group, label, cur, A, B, C
 ('tet','tet_centre',250.4,TA*32,TA*16,0),
 ('tet','tet_vertex',125.2,TA*16,TA*16,TA*16),
 ('tet','tet_adjacent',125.2,TA*16,TA*16,TA*16),
 ('tet','tet_edges',7.8,TA,TA,TA),
 ('rep','tet_repair_lock',62.6,TA*4,TA*4,8),
 ('rep','tet_repair_dirty',31.3,TA,TA,TA),
 ('rep','tet_repair_listed',31.3,4,4,4),
 ('rep','tet_repair_free',31.3,4,4,4),
 ('rep','tet_repair_alive+touched',15.6,2*TA,2*TA,2*TA),
 ('rep','tet_repair_touched_list',7.8,4,4,4),
 ('rep','plans+work+stuck+freed',14.0,14,14,14),
 ('rep','tet_repair_point',16,16,16,12),
 ('ring','face_rings_pool, in use',250.4,R*1.25*4,R*1.25*4,0),
 ('ring','face_rings_pool, spare + flux',323.1,323.1,R*1.25*4,0),
 ('ring','face_rings_start',31.3,TA*4,TA*4,0),
 ('ring','ring_start',32.8,32.8,32.8,0),
 ('ring','ring_length',32.8,8.2,8.2,0),
 ('face','owner+neighbour',65.6,65.6,65.6,0),
 ('face','face_area',196.9,196.9,98.4,0),
 ('face','face_centroid',196.9,196.9,98.4,0),
 ('cell','cell_face',65.6,65.6,65.6,64),
 ('cell','cell_face_start',4,4,4,4),
 ('cell','cell_face_cursor',4,0,0,0),
 ('cell','cell_volume',8,8,8,8),
 ('cell','cell_centroid',24,24,12,12),
 ('cell','positions',32,32,32,0),
 ('list','cell list (5 arrays)',37.3,0,0,0),
 ('hyd','hydro_cell_rows',184,184,92,76),
 ('hyd','hydro_Q',40,40,40,40),
 ('hyd','hydro_x',24,24,24,0),
 ('hyd','hydro_w',24,24,12,12),
 ('hyd','hydro_old_centroid',24,24,12,12),
]
for i, name in enumerate(['today', 'A trim', 'B + FP32', 'C structural']):
    total = sum(r[2 + i] for r in rows)
    n = budget / total
    print(f'{name:14s} {total:7.1f} B/cell  +gap at 512^3 {total + GAP / 512**3:7.1f}  largest n {n/1e6:6.1f} M = {n**(1/3):.0f}^3')
for r in rows: print(f'{r[0]:5s}{r[1]:32s}' + ''.join(f'{x:8.1f}' for x in r[2:]))
print('budget per cell at 512^3', budget / 512**3, 'per cell at 512^3 without the gap', GPU / 512**3)
for name, b in [('steady today', 2319), ('all FP32 on today', 2319 - 523), ('grad16+flux32 no library', 2319 - 92 - 73.5), ('start today', 1728), ('start beside 2p hydro', 1728 - 24 + 296), ('start no old mesh, no centres', 1184), ('same beside B hydro', 1184 - 24 + 188), ('rebuild-only float faces', 540), ('on-the-fly clip', 213)]:
    n = budget / b
    print(f'{name:32s}{b:8.0f} {n/1e6:7.1f} M {n**(1/3):6.0f}^3')
print('int limits: pool cap', 2**31 / 62.6 / 1e6, (2**31 / 62.6) ** (1/3), 'list cap', 2**31 / 16.41 / 1e6, (2**31 / 16.41) ** (1/3))
print('mixed 256 over by MB', 2446 * 2**24 / 1e6 + 1574 - 42405)
