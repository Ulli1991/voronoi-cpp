# Testing voronoi-cpp

Nine CTest programs in `src/test/` specify the library and the hydro; `voronoi_bench`
(`src/bench/`) adds the large-scale checks that are too slow for CTest.
Every test prints one `ok` or `FAIL` line per expectation and exits non-zero
on any failure. All tests run on the default Kokkos execution space, so a
CUDA build checks the device code and an OpenMP or Serial build the host
code.

## Running them

```sh
ctest --test-dir <build> --output-on-failure            # all nine
OMP_NUM_THREADS=1 ctest --test-dir <build-omp>          # CPU, one thread
```

On Raven, `scripts/bench_a100.sh <build-cuda>` (submit with sbatch, see the
README) runs the CUDA tests and the A100 checks below in one gpu1 job.

## The tests

CPU times: OpenMP build (gcc 15), one thread of a Raven login node
(Xeon Platinum 8360Y), 2026-10-31. On the A100 the seven 3D programs take about 35 s, the two 1D ones a few seconds.

| Test | n | CPU, 1 thread | What it specifies |
|---|---|---|---|
| `exact_predicates` | random + constructed | 0.1 s | orientation and in-sphere signs equal an independent integer evaluation (near-degenerate and 2^30-scale inputs included); ties under the symbolic perturbation are consistent from every corner order and from both sides of a triangle; periodic offsets take the nearest image; `snap(x, box)` maps any box onto [0, 2^30) and wraps the edge; `Box(lx, ly, lz)`: one step for every axis, sides whole numbers of steps (2 x 2 x 1/16 exact, 1 x 2 x 3 rounded), a cubic `Box` snaps as before, per-axis wrap and periods, grid positions of a 1 x 2 x 3 box snap to themselves; orientation and in-sphere across the thin side of a slab |
| `clipping` | 4096 | 15 s | on jittered, uniform, lattice, clustered and halo points: every cell certified, volumes positive and summing to the box, area vectors closing each cell, every face seen from both sides, every face centroid on the bisector with no generator closer (`support::check_cells`, brute force); the thread (rounded), warp and exact kernels give the same cells; a coarser cell list gives the same cells; a too small face pool grows; a particle at NaN and one at infinity are never candidates (every other cell has the neighbours and, to 1e-12, the volume of the build without them; bit-identical on CPU, on CUDA two cells differ in the last bits because the extra particles change grid levels nearby) |
| `mesh` | 4096 | 0.6 s | `from_rings` gives the same tetrahedra as a host construction from the rings, each once, with mutual adjacency and one representative per edge; volumes from stored and from walked rings equal clipping to 1e-12; the exact check passes; a small ring pool grows; the circumcentre of a sliver is exact; the 2D pieces of the dimension templates: `CellList<Exec, 2>` puts the slots in (tile, Morton key, id) order of a host sort (576 points, 2 x 1 tiles), 2D `tet_mesh::cells` on a hand-made square lattice gives 4 faces per cell, area h^2 and the centroid at the generator (1e-15) |
| `start` | ~4096 (13 layouts), 32768 | 12 s | the start (`tet_start::build`) is the Delaunay tetrahedralization of the snapped positions for jittered, uniform, clustered, lattice, wave, sc/bcc/fcc, icosahedral shells, planes and pairs, in boxes of side 1, 2 and 3, and in non-cubic boxes: jittered and an exact sc lattice in a 1:1:0.125 slab (64 x 64 x 8 = 32768), uniform and an exact bcc lattice in a 1:2:3 box (~4096): a brute-force oracle checks that it triangulates the box (every triangle twice with apexes on opposite sides, adjacency, all particles used, exact volume sum) and that every circumsphere is empty (exact, perturbed); every edge has one representative (also wave at 32768, the dropped-face regression); jittered needs no patch; the oracle rejects a mesh with one corner moved |
| `repair` | ~4096 | 10 s | steps of a smooth flow through `voronoi::Mesh`: jittered (0.03 and 0.3 spacings, 10 steps), lattice and wave (0.03 and 0.3, 4 steps; their starts are decided by the perturbation alone, wave's first step is the step-1 regression), shells@1e-9 (0.03, 2 steps), jittered in a box of side 2 (0.3, 3 steps), uniform in a 1:2:3 box (0.3, 3 steps), jittered in a 1:1:0.125 slab (32768, 0.3, 2 steps); after every step no failing triangle (brute force), the same Delaunay neighbours and face count as an exact rebuild by clipping, volumes within 1e-10, total volume the box, per-cell lists (`update_cells`, incremental after few flips) naming each face in both its cells in increasing id of the other particle |
| `voronoi_mesh` | 4096 | 2 s | the hydro contract of `voronoi::Mesh` on off-grid positions in a box of side 2: the first update builds an exact mesh; faces once with owner < neighbour, closing every cell; volumes fill the box; per-cell face lists name each face twice, in increasing id of the other particle; cell centroids equal clipping's; the same input gives the same volumes and centroids bit for bit; a permuted input gives the permuted faces; a local rebuild returns each face of the listed cells once with the mesh's area; updates repair and stay exact; on icosahedral shells@1e-9, where the device repair leaves stuck triangles, the step is exact with `Fallback::host` (local rebuilds on the host) and with `Fallback::rebuild`; in a 1:2:3 box the mesh is exact, its volumes fill the box and `box()` refuses it; a slab 4 cells thin is refused with the "cannot certify" error |
| `hydro` | 4096 (jittered, uniform) | 8.0 s | the finite-volume hydro (`src/hydro/`): HLLC and HLL equal LUNA's `hllc_flux_primitive` / `hll_flux_primitive` on 15 / 12 sample faces (values printed by LUNA, float64; within 1e-14), equal states give the exact flux, also through a moving face (F(U) - (w.n) U), swapping states and normal flips the flux, rotating states, normal and face velocity rotates the flux (1000 random rotations, 1e-13); HLLC on jittered and uniform random meshes, HLL on jittered, HLLC with stored float gradient weights (`weight32`) and with everything reduced (`lowweights`: float face rows and weights, FP16 gradients, float fluxes and Riemann; uniform within 1e-6, loops within 1e-5, float rows), first and second order, per-cell and per-face loops: a uniform moving state stays uniform to rounding (3 steps, within 1e-13), mass, momentum and energy of a rough state (a blast plus 30 % random perturbations) are conserved over 10 steps within 1e-14 (long double sums); two runs give the same bits; the two loops agree within 1e-12 (measured 4e-16 with HLLC, the same bits with HLL); moving mesh (points on the snapping grid, steps whose displacement is a multiple of a grid step): a uniform state with a bulk velocity stays uniform over 5 steps (1e-13; measured 5e-16), mass, momentum and energy are conserved over 10 steps with moving cells (1e-14), a blast moving with the box at Mach 12 equals the blast at rest cell by cell after 40 steps (1e-6; measured 7e-8, rounding grown through the blast) and in its radial density profile (1e-10; measured 1e-13), while on a static mesh the profiles differ by more than 1000 times that (measured 7e-2); two identical moving runs (a blast, 15 steps) give the same bits in time steps, point velocities, positions, volumes, centroids, state and face count, and every stored circumcentre equals a fresh `tet_mesh::circumcentres` computation bit for bit (the repair's flip order does not reach the geometry; the price, accepted by the owner: mesh step 2.4/2.5/4.7 % slower at spacings 0.03/0.1/0.3, research_notes/hydro_stage3_2026-10-31.md); in a (2, 1, 1) box a uniform state with bulk velocity (1, 0.5, -0.25) stays uniform on the moving mesh (1e-13; measured 5e-16), is conserved over 10 moving steps and the mesh equals an exact rebuild |
| `mesh1d` | 2048 | under 1 s | the 1D mesh (`voronoi::Mesh<1>`, `sorted_mesh.hpp`) against a host oracle, periodic and with walls, lines of length 1 and 3, uniform, lattice and clumps of snapped duplicates (ties by id): the sorted order, volumes and centroids exact in quarter grid steps of the 2^52 grid, volumes summing to the line in integers, faces once with owner < neighbour, area +-1, per-cell face lists by id of the other particle, the end cells reaching the walls; moving: after every step (small ones that keep the order, large ones that cross, points wrapping through L) the mesh equals a fresh build bit for bit, and the order is sorted again only when points crossed |
| `hydro1d` | 16-1024 | 5 s | the 1D hydro (`finite_volume_1d.hpp`): uniform states stay uniform (periodic with bulk velocity, reflective walls at rest; static and moving, order 0 and 1; 1e-13), mass, momentum and energy of a rough state conserved over 40 steps (1e-14; momentum only when periodic), two runs give the same bits (state and positions), inflow keeps its state; Sod (Toro 1) against the exact cell averages within LUNA's bounds at N = 128, 256, static and moving, uniform and jittered; **LUNA's own final states of Sod, Shu-Osher and Woodward-Colella at N = 16, walls included, equal ours to 1e-12** (values printed by LUNA, `luna_1d_values.hpp`; measured 7e-16 to 3e-14) in LUNA's number of steps; Shu-Osher moving at N = 1024: unregularised points cross, regularised ones do not |

### Oracles

Brute force exists only in tests and the benchmark, never in the library:

- `support::check_cells`: each sampled face centroid against every
  generator, about 2.5e8 distances (at n = 4096 every cell is sampled).
- The start oracle (`start_test.cpp`): every circumsphere against every
  particle whose x lies within the circumradius (sorted by x, all
  particles if that spans the box), exact in-sphere where a double
  prefilter is unsure; n ~ 4096, 32768 for the slab.
- `support::failing`: every shared triangle of the whole mesh, exact.
- `support::clipped` (the reference of `compare_with_rebuild`): an
  independent build of the same positions by clipping.

### What PASS means

- `voronoi_bench rebuild ... ` (`check_cells`): every cell certified, total
  volume within 1e-12 of the box, closure (|sum of area vectors| / sum of
  |area|) at most 1e-12, faces = 2 x owned faces, face centroids on the
  bisectors within 1e-9 (relative). Uniform random input at 2.1M fails
  "faces = 2 x owned" by a handful of faces: the double-precision clipping
  alone is not watertight there (the start repairs it; known, expected).
- `voronoi_bench step ... --verify` (`support::compare_with_rebuild`):
  no failing triangle, no clipping face the mesh lacks, mesh faces the
  clipping lacks only below 1e-9 spacings^2 (clipping drops rounding-level
  faces, the mesh keeps every Delaunay edge), largest relative volume
  difference below 1e-10.
- The start: `tet_start::Stats::exact` (the exact check passed).

## Regression tests kept

- Wave lattice, step 1 (`repair`: wave at 0.3 spacings): the device repair
  once dropped failing triangles beyond its work capacity; since the
  device tries every flip until one closes its cavity, it repairs the step
  alone (nothing sticks).
- Clustered input, missing face (`start`: every edge has one
  representative, wave at 32768): an edge whose owner cell dropped a
  rounding-level face had no representative and no Voronoi face.
- One-thread repair livelock (`repair` on one CPU thread): plans voted
  with their index, which on one thread ordered the winners in space and
  stalled the lattice's first step for 1000 rounds.

## The A100 checks (not in CTest)

`scripts/bench_a100.sh` runs, besides ctest:

```sh
voronoi_bench rebuild 2097152 <kind> warp 3                  # check_cells PASS/FAIL per kind
voronoi_bench step 262144 <kind> 0.3 3 --verify              # jittered uniform clustered halo lattice wave
```

and on non-cubic boxes (not in `bench_a100.sh`; job script in
research_notes/box3_2026-10-31.md):

```sh
voronoi_bench step 262144 <kind> 0.3 3 --verify --box=2,2,0.25   # 128 x 128 x 16: jittered uniform clustered sc@1e-6
voronoi_bench step 262144 <kind> 0.3 3 --verify --box=1,2,3      # uniform jittered
```

Each `verify:` line must end in `PASS`.

## The 1D tests against LUNA (not in CTest)

`scripts/dim1d_a100.sh <mode>` (see its head) runs both codes in one job on one node; its log holds the node and
`clock-<job>.csv` the clock. `scripts/compare_1d.py <runs> <out> <refs>` prints, per test and series, field L1 of rho,
v, P (the integral of |f_h - f_ref| dx / L of the code's reconstructed field, by Gauss-Legendre on the union of the
cell edges of both fields; never sampled at generators), the ratio to LUNA at the same N, the largest difference of
static runs from LUNA, and GPU-seconds and cell updates to a target error, interpolated between a code's own runs.
Sod's reference is the exact solution; Shu-Osher's and Woodward-Colella's a fine LUNA MC run,
`compare_1d.py ref <problem> <run> <refs>`, checked against AthenaK PPMX 16384. Results and pass bars:
research_notes/stage1_1d_2026-11-04.md.

## The 2D tests (`mesh2d`, `hydro2d` in CTest; KH on the A100)

`mesh2d`: predicates against an integer determinant; on six inputs in four boxes
brute-force oracles (empty circumcircles in exact integers, signed areas summing to
the box exactly, every cell clipped in long double against all particles); a repaired
mesh equals a fresh build bit for bit, with both fallbacks. `hydro2d`: uniform states,
conservation, two runs with the same bits, sound-wave order in cell averages over the
actual polygons, Sod, Noh, a Galilean blast.

KH: `scripts/dim2d_a100.sh kh <N...>` and `khbulk <u> <N...>`, one job per ladder, then
`scripts/compare_kh.py <runs> <logs...>`: M(t) against the Pencil 4096^2 curve, field L1
on block averages of the actual cells, GPU time to a target error. Moving-mesh M is
summed at cell centroids, where a cell's state belongs.

## The 3D gate of a dimension stage

`scripts/dim_gate_a100.sh` (MAIN and FIX: two CUDA build directories,
passed with `sbatch --export=ALL,MAIN=...,FIX=...`; Raven's sbatch does
not export the environment otherwise) runs, interleaved: ctest of FIX;
warp rebuild at 2.1M on the six inputs; `step 262144 <kind> 0.3 3 --verify`
on the six inputs; steps at 0.03 / 0.1 / 0.3 spacings at 2.1M (twice each,
`--memory`, `cells_checksum`); the moving hydro step at 128^3 (twice); two
moving 128^3 runs of 200 steps per build and one run each of the static,
order 0, per-cell moving and HLL moving paths (50 steps), hashing the final
U, x and volume. `python3 scripts/gate_table.py <log>` prints the
throughput table (branch / main), whether every `cells_checksum` agrees,
and the hashes. PASS: equal checksums and hashes, verify 18/18 on both,
every rate within 1 % (a larger difference is reported with what it buys).
