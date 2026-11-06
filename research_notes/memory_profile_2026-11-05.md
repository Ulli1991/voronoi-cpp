# Memory profile on one A100, 2026-11-05/06

voronoi-cpp ffb6060, luna-cpp 1052464 (pin ffb6060), Kokkos Tools. Measure only: no default changed. Jobs 31930132,
31949313-21, 31950147-48. Scripts: voronoi-cpp `scripts/memprof/`, luna-cpp `scripts/memprof_hydro_a100.sh`.

**Answer.** Today's peak is its steady state: 2319 B/cell, fixed from the first step, no creep over 925 steps. 512^3 on
one 40 GB A100 is **not reachable with a persistent moving mesh and two passes**: the budget there is 304 B/cell and the
floor is about 470 B/cell (estimate; about 440^3). Trimming and FP32 reach about 300^3 (estimate), and only if the start
shrinks too. The only route under 304 stores no mesh at all, and gives up exact conservation.

Measured unless marked *est.*: estimates are arithmetic on measured sizes; none was built or run, and no speed or accuracy
cost was measured. Largest grids use 42405 MB less 1574 MB of overhead, 40831 MB, with no margin.

## How it was measured

`kp_memlog.so` (ours, on the Kokkos Tools interface) streams every allocation, so a run that dies leaves its log, and
samples the driver (`cuMemGetInfo`) and RSS at 10 Hz. `scripts/memprof/probe.py` adds, in the build trees only, an
env-guarded line of capacity against used, and a forced rebuild; it is not committed.

Checks on 128^3 steps: `kp_memory_usage` and `kp_memory_events` peak at 3996.6 MiB (4190.7 MB), `kp_memlog` 4191 MB, the
`memory:` tracker 4190.72 MB. At 256^3: tracker 38909.8 MB, `kp_memlog` 38910 MB, README 2319 B/cell. The array sum below
gives 2319.2.

The gap, driver minus Kokkos, at the 256^3 peak: 1.466 GiB (1574 MB), the "1.6 GB". Of it 0.422 GiB exists before any
kernel (CUDA context), 0.873 GiB appears at the first clipping kernel with no allocation and stays (kernel-local memory,
the same at 128^3), and about 0.17 GiB comes later (other kernels or allocation rounding; not separable here). 1.31 GiB at
128^3, so mostly independent of n. nvidia-smi 38598 MiB (40473 MB) against driver 40483 MB.

## Largest arrays: moving Sedov 256^3, two-pass, at the peak (36.24 GiB, 2319 B/cell)

P permanent; S per step (no allocation, reused). "FP32" is the array in float on today's layout, with B/cell saved: every
one is *est.* except where marked. Savings need accuracy checks. Fixed-order sums stay bit-reproducible in float, so
reproducibility rules out none of these; precision does.

| Array | GiB | B/cell | Life | % | FP32 | Saved | Repo |
|---|---:|---:|---|---:|---|---:|---|
| `face_rings_pool` spare + hydro fluxes | 5.05 | 323.1 | S | 13.9 | flux32 hits the pool floor (below) | 73.5 measured | both |
| `face_rings_pool` in use | 3.91 | 250.4 | S | 10.8 | none: integers | 0 | lib |
| `tet_centre` | 3.91 | 250.4 | P | 10.8 | relative float, 16 B; slivers risk it (aspect 88 seen) | 125 | lib |
| `face_area` | 3.08 | 196.9 | P | 8.5 | float, if it replaces the double | 98 | lib |
| `face_centroid` | 3.08 | 196.9 | P | 8.5 | float, same | 98 | lib |
| `hydro_cell_rows` (W 56, gradients 128) | 2.88 | 184.0 | P | 7.9 | grad32 64, grad16 92 measured; W no: differences are formed in double | 92 | hydro |
| `tet_vertex` | 1.96 | 125.2 | P | 5.4 | none: integers | 0 | lib |
| `tet_adjacent` | 1.96 | 125.2 | P | 5.4 | none: integers | 0 | lib |
| `cell_face` | 1.03 | 65.6 | P | 2.8 | none | 0 | lib |
| `face_rings_owner`, `_neighbour` | 1.03 | 65.6 | P | 2.8 | none | 0 | lib |
| `face_rings_ring_start`, `_ring_length` | 1.03 | 65.6 | P | 2.8 | none | 0 | lib |
| `tet_repair_lock` | 0.98 | 62.6 | P | 2.7 | 32-bit votes, not float: see savings | 0 | lib |
| `hydro_Q` | 0.63 | 40.0 | P | 1.7 | no: conservation, and P from E at Mach 43 | 0 | hydro |
| cell list, 5 arrays | 0.58 | 37.3 | P, idle | 1.6 | free it instead | 0 | lib |
| `positions` | 0.50 | 32.0 | P | 1.4 | no: 2^30 grid needs 30 bits, float has 24 | 0 | lib |
| `face_rings_start` | 0.49 | 31.3 | P | 1.3 | none | 0 | lib |
| `tet_repair_dirty`, `_listed`, `_free` | 1.47 | 93.9 | P | 4.0 | none | 0 | lib |
| `cell_centroid` | 0.38 | 24.0 | P | 1.0 | relative float | 12 | lib |
| `hydro_old_centroid` | 0.38 | 24.0 | P | 1.0 | relative float | 12 | hydro |
| `hydro_w` | 0.38 | 24.0 | P | 1.0 | float | 12 | hydro |
| `hydro_x` | 0.38 | 24.0 | P | 1.0 | no: float cannot hold a drift against the box | 0 | hydro |
| `tet_repair_point` | 0.25 | 16.0 | P | 0.7 | no: exact predicates | 0 | lib |
| `cell_volume` | 0.13 | 8.0 | P | 0.3 | no: Q / V noise breaks a uniform state | 0 | lib |
| other repair state | 0.47 | 29.6 | P | 1.3 | none | 0 | lib |
| `tet_edges`, `cell_face_start`, `_cursor` | 0.20 | 15.8 | P | 0.7 | none | 0 | lib |

All FP32 on today's layout: 2319 - 523 = **1796 B/cell, 283^3** (*est.*), against 260^3 today. That is the steady state
only; the start stops at 273^3 beside the hydro, below. A float W, which no preset offers, would add 28 B/cell at most.

Mesh alone: 1974 B/cell at the end of the start (33125 MB). The bench's own copy of the positions adds 24 (1998), and work
list growth at 0.3 spacings 8 more (2007). Plain clipping: 701 B/cell at 128^3, 656 at 256^3, mostly `face_area` and
`face_centroid`, 264 each.

## Precision presets, two-pass, all that `hydro_sedov` offers

B/cell from 128^3 (20 steps; the default and grad32 agree at 256^3). No preset has float Q, volumes or cell centroids:
`precision.hpp` fixes them as double.

| Preset | B/cell | 256^3, driver MB | Largest cube |
|---|---:|---|---:|
| default, riemann32 | 2319 | 40483 | 260 |
| grad32 | 2255 | 39410 | 262 |
| flux32 | 2246 | 39261 | 262 |
| grad16 | 2227 | 38940 | 263 |
| mixed16, low | 2417 | 42121, 284 MB spare | 256 |
| mixed | 2445 | fails | 255 |
| weight32 | 2516 | fails | 253 |
| geo32 | 2582 | fails | 251 |
| lowweights | 2614 | fails | 249 |
| weight64 | 2713 | fails | 246 |

One pass: 2298 double, 2334 mixed. Static: 2250. Whole-run accuracy of the presets was not re-measured here.

The presets save little for two reasons. Float face rows sit beside the double arrays, +263 B/cell. flux32 cannot go below
the spare pool, 250 B/cell, against 318 of double fluxes: of its 159 B/cell only 73.5 are saved.

## Peak timeline, 256^3 two-pass

| Stage | B/cell |
|---|---:|
| Start, first assembly | 1406 |
| Start, second assembly: old and new mesh both live (44 bad tetrahedra, 830 cells patched) | 1728 |
| Mesh ready | 1974, then 1950 without the bench's copy |
| Hydro set up | 2246 |
| First step: spare pool grown for the fluxes, freed first, so never held twice | **2319** |
| Every later step, to t_end (925 steps) | 2319 |

Transients do not exceed steady state. Nothing allocates per step.

Not reached in any run: tetrahedron growth. `reserve` resizes array by array, so the worst moment holds old and new
`tet_centre`, about 4.4 GiB (*est.*) against 1.8 GiB free: a two-pass run at 256^3 would die there. Most tetrahedra seen:
7.01 per cell of 7.82.

## Capacity against used (per cell)

| Item | Used, highest | Capacity | Note |
|---|---:|---:|---|
| Tetrahedra | 6.96 Sedov, 7.01 shear | 7.82 | 1/8 margin; 0.8 % used |
| Faces | 7.955, falls to 7.82 | 8.20 | 3 % |
| Cell list entries | 15.9 | 16.4 | |
| Ring entries live | 41.7 | 62.6 | superseded rings fill the rest: 2 compactions in 925 Sedov steps, 242 in 2000 shear steps at 128^3 |
| `cell_rings` at the start | 59.5 | 64 | |
| Created tetrahedra list | 0.39 | 1.96 | |
| `listed` | 0.36 | 7.82 | |
| Free slots | 0.29 | 7.82 | |
| Work list | 0.29 | 0.25, grew to 0.44 | the one list that grows |

## Leaks and creep

None. Two-pass Sedov to t_end: Kokkos 36.238 GiB and driver 37.703 GiB, flat from step 1 to step 925. Shear, 2000 steps at
128^3 and 400 at 256^3: flat, 3.92 and 31.16 GiB, aspect up to 88. Capacities never shrink as faces fall. 1298
`TeamScratchMemory` events are 0 bytes.

## Rebuild beside the mesh (voronoi-cpp #4)

**As filed, fixed at ffb6060**: `rebuild()` now calls `forget()`. `distortion_test pancake` at 256^3 rebuilt 3 times, peak
1995 B/cell, exit 0; a forced rebuild in the bench passes too. Two meshes at once (`compare_with_rebuild`) still cannot fit.

**Beside the hydro it depends on the integrator.** A forced rebuild passes on one pass and dies on two (`tet_vertex`,
1.739 GiB; job 31949321). Cause: `const Geometry geo = geometry_;` at the top of `step_two_pass()` keeps managed references
across `move()`, which empties `geometry_` for that reason. 8.77 GiB of old area, centroid and list arrays stay live: the
two runs differ by 12.02 GiB at the failure, that plus the 3.25 GiB of `held_` and old centroids. Scoping `geo` should
bring the rebuild to about 2000 B/cell (*est.*), which fits. Owner: luna-cpp.

## Mixed with two passes (luna-cpp #8)

Mixed at 256^3 is 206 MB over: 2446 B/cell, `hydro_old_centroid` fails. Freeing the idle cell list after the start gives
626 MB, so it fits with about 420 MB spare (*est.*). mixed16 already fits. The real fix is the first row of the savings.

## Savings, by bytes (256^3 two-pass)

Duplicates: positions are held three times (`hydro_x`, `positions`, `tet_repair_point`), and face geometry twice under
float rows. Kept after last use: the cell list, `cell_face_cursor`.

| # | Change | Saves B/cell | Owner | Breaks or costs |
|---|---|---:|---|---|
| 1 | Float faces replacing the double area and centroid; owner and neighbour in the row | 197 (*est.*) on default, 459 on mixed | library, hydro picks it | volumes and centroids summed from float, or geometry in the sum; closure about 1e-7; mesh tests |
| 2 | `tet_centre` float, or kept only inside `geometry()` | 125, or 250 (*est.*) | library | slivers; or every centre each step, not only new ones |
| 3 | flux32 with a smaller spare pool | 115 (*est.*; 73.5 measured for flux32 alone) | hydro, library | as flux32; compaction more often |
| 4 | Tetrahedra 1/32 spare, not 1/8 | 56 (*est.*) | library | growth sooner, and growth does not fit at 256^3 |
| 5 | Repair lists to 1 per cell; `dirty` a byte; 32-bit votes | 112 (*est.*) | library | lists must grow; 32-bit votes collide across rounds, so a reset |
| 6 | grad16 | 92 measured | hydro | an existing preset |
| 7 | One position array, grid integers | 56 (*est.*) | library API, hydro | hydro bits change; touches every read of `positions()` |
| 8 | Ring pool 1.25x, not 1.5x | 42 (*est.*) | library | more compactions |
| 9 | Free the cell list, `cell_face_cursor` | 41 (*est.*) | library | rebuild and `clip()` allocate again |
| 10 | `ring_length` 16-bit | 25 (*est.*) | library | none known |
| 11 | Float `w`, old and cell centroids | 36 (*est.*) | hydro, library | accuracy check |

## Host memory

No large host mirror in the library during steps. RSS 1.74 GiB through the run, 4.11 GiB at the very end (final checksum;
Slurm MaxRSS 4.2 GB). The largest is in the bench: `hydro_sedov` keeps `positions` and `volume` mirrors, 0.625 GiB, all
run, and could drop them. The host fallback was never exercised here (`host_flips=0`), so its mirrors are unmeasured.

## 512^3 on one A100

Budget: 40831 MB / 134.2 M = 304 B/cell. Levels, all *est.*:

| Level | Steady B/cell | Steady fits |
|---|---:|---:|
| Today | 2319 | 260^3 |
| Trim only, rows 4, 5, 8, 9, 10 (no change of arithmetic) | 2049 | 271^3 |
| All FP32 on today's layout | 1796 | 283^3 |
| Trim + all FP32 | 1495 | 301^3 |
| No rings, no stored faces or centres, flux not stored | 532 | 425^3 |
| Same, no `cell_face` either (one tetrahedron per cell, walk) | 468 | 443^3 |

The start binds first. It is 1728 B/cell (287^3), 2000 for a rebuild beside the hydro (273^3), so no steady saving helps
above that until it shrinks. Dropping the old mesh between assemblies and deferring `tet_centre` gives about 1184 (325^3),
or about 1340 beside the trimmed FP32 hydro (312^3). Above that the build must leave the device, for example clip in batches and
assemble on the host; a rebuild mid-run would then evacuate too.

Minimum for a persistent mesh, array by array, B/cell *est.*:

| Array | Min | Why it cannot go |
|---|---:|---|
| `tet_vertex` + `tet_adjacent` | 230 | 7.17 tetrahedra x 32 B: this is the persistent mesh; alone 75 % of the budget |
| Repair state | 68 | flags, one list each, votes, plans, integer positions for the exact predicates |
| `tet_edges` | 7 | which tetrahedron represents an edge |
| Q, V | 48 | the state; double |
| W^n, gradients (grad16), both kept across the update by two passes | 76 | W without c and r |
| `w`, old and new centroids, float | 36 | regularisation, two-pass extrapolation |
| Cell to tetrahedron | 4 | or `cell_face` plus start, 68 |

Structural changes against 304:

| Change | B/cell | Fits | Cost |
|---|---:|---:|---|
| No rings | removes about 350, and the 250 floor of the spare | not alone | faces walk tetrahedra each sweep |
| On-the-fly geometry | above, 468-532 | no | about 6 M cells/s, 10x slower (rough *est.*) |
| Smaller tetrahedra | needs under about 60 against 230 | only so | compact structures not evaluated, flips on them unproven |
| Rebuild only, float faces stored | 540 | no, 423^3 | clip every step, 40 M cells/s at best |
| Clip per sweep, nothing stored | 213 | yes, 577^3 | about 10 s/step, 5x today's cost per update; clipped faces do not match from both sides (the start patches 830 cells), so **exact conservation is lost** |

Integer limits come earlier too: the ring pool is indexed by `int`, so at 1.5x capacity it overflows at 325^3, and
`cell_face` with its spare at 508^3. Grids above about 325^3 need 64-bit offsets, so 512^3 needs them at any level.

Worth saying plainly: 300^3 is the realistic ceiling on one A100 with this design, and it takes the start work as well.
512^3 takes more GPUs: today's 2319 B/cell needs 8 A100s; about 1500 B/cell needs 5. Multi-GPU does not exist yet, and
the overhead per GPU and ghost cells are not in those counts.

## Not done

No tetrahedron growth was run. The shear runs have no hydro. Presets ran 20-40 steps, and only the default ran to t_end.
