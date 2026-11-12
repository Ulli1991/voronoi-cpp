# Delaunay-first start (idea D), 2026-11-12 (branch delaunay-first from main 9e9ec03)

Question: can the exact start (and the rebuild) skip clipping by building the
Delaunay tetrahedralization directly on the GPU with the flips we already have
(tet_repair's exact 2-3 and 3-2 flips, exact predicates with symbolic
perturbation), and reach the owner's 5× (88 M cells/s for the start)?

Answer: **no, not with flips.** Both designs below reach the exact mesh
(same `geometry_checksum`, `faces_checksum` and `lists_checksum` as main
whenever they finish), but they are 10 to 40 times slower than clipping. The
floor is the number of flips: inserting points into a Delaunay mesh costs
13.2 to 13.9 flips per cell, and our device repair flips at about 17 to 21 M
flips/s, so the flips alone cap a Delaunay-first start at about 1.3 M cells/s
against main's 4.0 to 17.5 at 128³ (3.5 to 11.9 at 256³). Batches also leave
flips no 2-3 or 3-2 flip can make; the host fallback takes seconds and at
256³ never finishes, so there D finishes on no input. Nothing lands; the code stays on the branch as a
prototype.

All runs: one A100 40 GB at 1305 MHz application clock (1410 max), double,
`dfirst_bench` (src/bench/dfirst_bench.cpp), points from `make_points` in slot
order as in `voronoi_bench step`. Main's start is the warm `start_ms` of
`voronoi_bench` (clipping with rings and `tet_start::build`, median of three),
measured in the same process before the prototype. Logs:
`build-dfirst/jobs/` in the `voronoi-cpp-dfirst` worktree on Raven.

## Design 2: lattice plus motion through update()

The points are paired with the sites of a 128³ lattice by rank in slot order,
the lattice's mesh is built (by clipping here; a closed form would do), and
the points move from their sites to their positions in equal steps through
`Mesh::update`, i.e. the existing repair. Job 32235216 (gpu1).

| input | shift from site, mean / largest (spacings) | steps | flips per cell | repair rounds | stuck | M cells/s | main's start |
|---|---|---|---|---|---|---|---|
| jittered | 0.096 / 0.17 | 1 | 5.13 | 43 | 0 | 3.5 (repair 511 ms + geometry 83) | 17.4 |
| uniform | 10.0 / 89.8 | 100 (0.9 spacings each) | 117.6 | 11691 | every step (7.8 M entries), each step rebuilt by clipping | 0.15 | 7.4 |
| uniform | 10.0 / 89.8 | 90 (1 spacing each) | 117.1 | 11546 | every step (9.2 M entries), rebuilt | 0.15 | 8.5 |
| wave | 1e-5 / 2e-5 | 1 | 5.10 | 44 | 2, finished on the host | 2.1 | 3.4 to 4.0 |

- The best case is jittered input, 0.1 spacings from a lattice, one update:
  5.1 flips per cell, because the lattice is fully cospherical and every cube
  is re-triangulated. That alone takes 511 ms, 4× main's whole start.
- Other inputs have no lattice of their own: pairing by rank gives shifts of
  10 spacings on average and 90 at most (uniform; clustered and halo are
  worse). Every step inverts tetrahedra, the repair gets stuck in every step
  and `update()` rebuilds by clipping each time. Job 32236275 (gpudev, at most
  10 steps of 1 spacing, 150 s per input): clustered and halo have mean
  shifts of 55 and 51 spacings (largest 110); the first step makes 12.4 and
  12.1 M flips in 696 and 568 rounds, leaves 1.56 and 1.37 M stuck entries
  and is rebuilt by clipping; neither finished its 10 steps in 150 s.
- Lattice input is its own lattice (no move, 0 flips). Wave (1e-5 spacings
  from the lattice) is like jittered: 5.1 flips per cell, 44 rounds, 2 stuck
  entries finished on the host, 977 ms (2.1 M cells/s), exact.
- Verdict: dead for every input, including the best case.

## Design 1: batched insertion with flips (gDel3D-like, on the torus)

`src/voronoi_construct/tet_insert.hpp`, reached through
`Mesh::set_start(voronoi::Start::delaunay)` (default stays clipping; a start
that does not finish exactly falls back to clipping):

1. Coarse mesh: every 64th particle in slot order (listed by ascending id, so
   symbolic perturbation breaks ties as for all particles) built by main's
   clipping start; the stride halves if that is refused (small clustered
   sets).
2. Rounds: each particle not yet in walks from a tetrahedron of the nearest
   inserted particle before it in slot order (visibility walk, exact
   orientations), votes for its tetrahedron, nearest the centroid wins; the
   winners split their tetrahedra 1-4 (one per tetrahedron), outer faces are
   joined across neighbours that split too; the new tetrahedra are listed
   dirty and `tet_repair::repair` flips them to Delaunay; stuck triangles go
   to the host fallback `tet_flips::finish` (up to one per 500 particles).
3. Compact, `tet_mesh::represent`, then `tet_start::check` (exact) decides.

Particles on a face or edge of their tetrahedron (orientation 0) wait for a
later round; 2-6 and edge splits are not written.

128³ (2 097 152 cells), job 32236218 (gpudev), each input's main and
Delaunay-first (D) builds in one process; D's phase times from its last build:

| input | main start ms (M cells/s) | main `Mesh` build ms | D exact | D build ms (M cells/s) | rounds | flips per cell | flip rounds | walk steps per cell | D: flips / host / locate / split / coarse / check ms |
|---|---|---|---|---|---|---|---|---|---|
| jittered | 120 (17.5) | 196 | yes | 5435 (0.39) | 4 | 13.4 | 262 | 12.1 | 1441 / 2708 / 19 / 7 / 10 / 68 |
| uniform | 247 (8.5) | 265 | no: host left entries | 3858, then clipping | 3 | 13.2 | 268 | 14.2 | 1467 / 3158 / 26 / 7 / 10 / - |
| clustered | 274 (7.7) | 332 | no (yes in job 32235596) | 7382, then clipping | 2 | 7.4 | 190 | 12.0 | 885 / 4727 / 1368 / 3 / 39 / - |
| halo | 212 (9.9) | 233 | no: host left entries | 6065, then clipping | 2 | 7.4 | 196 | 11.6 | 892 / 4895 / 15 / 3 / 27 / - |
| lattice | 318 (6.6) | 353 | no: every particle on a face or edge | 418, then clipping | 1 | 0.45 | 41 | 4.2 | 51 / - / 4 / 0.3 / 16 / - |
| wave | 521 (4.0) | 545 | yes | 5493 (0.38) | 4 | 13.5 | 269 | 12.2 | 1600 / 3849 / 22 / 7 / 24 / 70 |

Per insertion round (job 32235596, the same code without the host limit):
jittered inserted 222k, 1.22 M, 621k, 3.6k particles with 2.3, 15.7, 10.1,
0.06 M flips in 85, 106, 64, 30 flip rounds, and left 309, 2807, 622, 0 stuck
entries (0.1 to 0.2 % of the insertions); clustered took 6 rounds (215k, 962k,
799k, 86k, 1.3k, 7) with 133, 1655, 489, 0, 0, 0 stuck; wave as jittered. The
first round of lattice input finds all 1.87 M remaining particles on a face or
edge and leaves 504k stuck entries. The flips and the host fallback are not
deterministic (votes and slots race), so whether a host repair finishes
varies: clustered finished exactly in job 32235596 (5509 ms, 0.38 M cells/s,
13.9 flips per cell) and not in 32236218.

256³ (16 777 216 cells), jobs 32236687 and 32236688 (gpudev). D finishes
on no input: after two rounds the host fallback leaves stuck entries, and
the build falls back to clipping (D's "build ms" is the failed attempt plus
the clipping):

| input | main start ms (M cells/s) | main `Mesh` build ms | D build ms | inserted before giving up | flips per cell so far | flip rounds | stuck entries | D: flips / host ms |
|---|---|---|---|---|---|---|---|---|
| jittered | 1407 (11.9) | 2187 | 21249 | 70 % | 8.6 | 189 | 27 393 | 7858 / 11094 |
| uniform | 1955 (8.6) | 2470 | 16855 | 58 % | 7.4 | 206 | 14 044 | 7139 / 6899 |
| clustered | 2294 (7.3) | 2711 | 16606 | 58 % | 7.5 | 211 | 14 278 | 6913 / 6781 |
| halo | 2682 (6.3) | 3424 | 19825 | 58 % | 7.4 | 203 | 15 212 | 7592 / 8768 |
| lattice | 2623 (6.4) | 3114 | 3764 | 11 % (rest on faces or edges) | 0.46 | 43 | 4 010 694 | 416 / - |
| wave | 4780 (3.5) | 5936 | 26938 | 70 % | 8.6 | 191 | 31 442 | 8842 / 12158 |

The device flip rate at 256³ is 18 M flips/s (jittered: 144 M flips in
7858 ms), as at 128³.

- **Exactness**: where D finished (jittered and wave in both 128³ jobs,
  clustered in one; uniform, jittered and wave at 32³), its mesh has the same
  `geometry_checksum`, `faces_checksum` and `lists_checksum` (each cell's
  sorted neighbour ids) as main's start, bit for bit. Where it did not, the
  start fell back to clipping and the result is main's.
- **Flips**: 13.2 to 13.9 per cell when all particles go in, 260 to 370
  device flip rounds. The device repair does 17 to 20 M flips/s here
  (jittered: 28.2 M flips in 1441 ms), as in design 2 (21 M/s). Flips alone
  are 1441 ms, 12× main's start.
- **Stuck flips**: batches leave triangles no 2-3 or 3-2 flip repairs (a
  single insertion never does): 0.1 to 0.3 % of a round's insertions. The host
  fallback takes 2 to 5 s at 128³ and does not always finish (uniform, halo).
- **Point location is cheap**: 12 to 15 walk steps per cell, 15 to 26 ms
  (one clustered run 1368 ms: walks from a far slot neighbour); splits 3 to
  8 ms; the coarse clip 10 to 101 ms.
- **Memory**: the peak of a first build is the persistent mesh in both paths,
  1862 to 1933 B/cell at 128³ and 256³, the same to the byte; D's
  temporaries (7.25 slots of tetrahedra per cell in the repair state, about
  700 B/cell) stay under it.

## Why D cannot beat clipping by a large factor

- A periodic Delaunay mesh has about 6.8 tetrahedra per cell. A 1-4 split
  adds 3, a 2-3 flip adds 1, a 3-2 flip removes 1, so any insertion scheme
  needs at least 3.8 net 2-3 flips per cell; ours makes 13.4 (cancelling
  3-2 flips). At today's 17 to 21 M flips/s the minimum alone is 180 to
  220 ns per cell (4.5 to 5.5 M cells/s), and the measured 13.4 flips are
  650 to 800 ns (1.3 to 1.5 M cells/s).
- 5× on the start (88 M cells/s, 11 ns per cell) would need flips about 60×
  cheaper than today's repair (under 1 ns each) with the measured count, or
  15× with the theoretical minimum, plus no host fallback. A flip reads and
  writes 5 to 6 tetrahedra and their neighbours' adjacency, a few hundred
  bytes, and runs 4 to 6 exact in-sphere tests; the repair's kernels are
  latency-bound (10 to 15 % warps active, docs/measure_2026-11-12.md).
- For comparison, gDel3D (Cao et al. 2014, the same scheme with star splaying
  for stuck flips) gave 2.7 to 4.1 M cells/s on our A100 in the library
  benchmark and failed at 256³.

Clipping remains the path for the start and the rebuild. Ideas that remain:
fewer instructions per clip (C, R16), and a cheaper `from_rings` for the start
(docs/ideas.md K5). Design 3 (reading gDel3D, BSD-style licence) was not
needed beyond its published scheme.

## Code on the branch (not for merging)

- `src/voronoi_construct/tet_insert.hpp`: the insertion start.
- `voronoi_mesh.hpp`: `voronoi::Start`, `Mesh::set_start`, `insert_stats()`;
  rebuild sizes the face rings from Euler (n + T faces, 6 ring entries per
  tetrahedron) on that path. Default unchanged.
- `src/bench/dfirst_bench.cpp`: `insert` and `motion` modes, with the three
  checksums.

Not run, since nothing lands: ctest, fuzz smoke, the 1e6 fuzz batch, CI's
steps.
