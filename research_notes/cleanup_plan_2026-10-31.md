# Cleanup plan, 2026-10-31 (phase 1: review only)

Starting point: main fa6b61c (library 4,208 lines: shell_voronoi 536,
shell_voronoi_warp 648, exact_predicates 205, tet_mesh 672, tet_start 559,
tet_repair 625, tet_flips 810, neighbor_search 153; tests + bench 1,321).
Nothing here is done yet. The plan runs after the four pending branches are
merged:

| branch | what | library lines (numstat vs main) | touches |
|---|---|---|---|
| `worktree-agent-a161d67ffded013a4` | adaptive cell list | +219 | neighbor_search, shell_voronoi (thread walk, `Stencil`, `widen_faces`), warp |
| `worktree-agent-a7d30806c1971f50c` | faster cuts | +1 | warp (`Polyhedron`, `clip`, face output) |
| `memory-on-fa6b61c` (rebase of `...a73100f894d0816e7`) | memory | +208 | `Cells` ring pool, tet_mesh, tet_repair `reserve`/`reserve_work`, tet_start, 32-bit points |
| `worktree-agent-a07689b0a6216e0d8` | speed + fix (uncommitted) | ~+40 | tet_repair work/stuck growth, `tet_flips::finish`, face rings |

Estimated library after the merges: **~4,700 lines**. Two merge points
to resolve on the way, before any cleanup:

- The adaptive branch predates `tet_start`. Its `Grid` drops
  `cells_per_side`, `cell_width` and `rank()`, which `tet_start::detail::exact_cells`
  still uses (it copies the old ring walk). The exact clipping has to be
  moved to the adaptive walk at merge time anyway; do it as step C1a below
  (one shared walk), not as a third copy.
- Memory's `reserve_work` (grow before a round overflows) and the speed
  branch's `grow` lambda in `repair` do the same thing. Keep one (memory's
  is the more complete: it also grows the tetrahedron capacity).

## Findings that are not cleanup

- **Bug, box != 1.** `tet_repair::detail::snap` (used by `prepare` and
  `move_screened`) snaps `x(i, a)`, `tet_start::snap` snaps `x(i, a) / box`,
  and the sliver path of `tet_mesh::circumcentre` divides by box. With
  box != 1 the repair works on a different grid than the start (and
  coordinates beyond 2^30 break `delta`). Every test and the bench pass box
  = 1, so nothing catches it. Still present on `memory-on-fa6b61c`.
- `tet_flips::finish` falls back to the whole mesh (`finish_everywhere`)
  only when a local result "does not fit its border". By construction this
  should not happen: host flips need both tetrahedra inside the region
  (open faces are -1), and `rebuild` only accepts a result that matches the
  old boundary face for face, open faces included. So `closed` should
  always be true (verify, C3a).
- On CPU the clipping test's "warp and thread kernels agree" compares the
  thread kernel with itself (`construct_warp` falls back to it on non-CUDA
  backends), so CI never checks that claim.

## C0. One snap, correct for any box (do first after the merges)

What: one kernel `exact_predicates::snap(exec, x, box, point)` (and the
scalar `snap(x / box)`), used by tet_start, `tet_repair::prepare`,
`move_screened`, and the mesh class (C5). Add box = 2 (or 3) cases to the
start and repair tests.
Why: it fixes the bug above, removes two copies, and gives one definition
of "on the grid".
Files: exact_predicates, tet_start, tet_repair, tests. Saves ~10 lines.
Risk: none at box = 1 (same bits). Depends on: memory (32-bit points).

## C1. Clipping: two implementations instead of three

Today there are three: the warp kernel (CUDA, no rings), the per-thread
kernel `construct_pass<Real, Planes, Vertices>` (non-CUDA backends,
warp fallback, rings, big-capacity pass), and the exact clipping in
`tet_start::detail::exact_cells` with its own `Cell`, `set_vertex`,
`inside`, `start_cube`, `compact_planes`, `clip`, `Candidate`, walk and
face walk. About 200 lines are near-copies of the thread kernel.
After the adaptive cell list the warp kernel leaves almost nothing to a
fallback: on 2.1M cells, 0 uncertified cells, and 21 + 2 overflow cells on
clustered, 138 + 35 on halo, 4 on uniform, 0 on jittered.

Proposal: **the exact kernel becomes the only per-thread kernel**,
templated on capacity (48/64 and 128/256 are two instantiations of one
kernel, not two implementations). It serves as the warp fallback, the
non-CUDA rebuild and the tet_start patch. The thread kernel goes.

- **C1a. One walk.** Pull the adaptive walk (stencil, level change,
  `stencil_cell`, nearest-first buffer and `flush`) out of the thread
  kernel into one device function, roughly
  `walk(grid, stencil, t, p, reach2, clip_candidate)`, that takes the cut
  as a callback. Both per-thread kernels use it until C1b. The warp walk
  stays separate (32 grid cells per lane batch, warp sort).
  Saves ~70 lines (exact_cells' copy of the walk) and makes the
  adaptive merge work for tet_start. Depends on: adaptive.
- **C1b. Exact kernel with geometry, thread kernel removed.** The exact
  vertex is the circumcentre -w / (2 o) (in grid units, w and o rounded
  once), so the same face walk can sum volume (and centroid, if C1d keeps
  them) from positions accurate to ~2 ulp. That is more accurate than
  the thread kernel's intersections. Adds ~40 lines. Then delete from
  shell_voronoi.hpp `Polyhedron`, `intersect`, `start_cube`,
  `compact_planes`, `clip`, `Candidate`, `Pass`, `construct_pass`,
  `construct_with_overflow` and the second pass of `widen_faces`
  (~420 lines after the adaptive merge). Move `exact_cells` and its
  helpers out of tet_start.hpp into the clipping header (for example
  `shell_voronoi_exact.hpp`). tet_start keeps `check`, `grow`, `build`
  (~230 lines).
  **Gate (measure before deleting):** the exact kernel on *all* cells
  against the thread kernel, on jittered, uniform, clustered, halo,
  lattice and shells@1e-9, on the A100 and on 1 CPU thread (ctest
  time). Known so far: exact clipping of all 2.1M cells takes 230 ms
  (lattice) and ~500 ms (wave, sc@1e-6); the thread kernel with rings
  takes 340 ms jittered (235 ms after the adaptive branch). The fallback
  handles at most ~200 cells per 2.1M on CUDA, so GPU speed is not at
  stake. Accept if ctest on CPU grows by at most ~20 %.
  Fallback plan if the exact kernel is much slower on random input on CPU:
  keep two per-thread kernels, but share `start_cube`, `compact_planes`,
  the hole-closing loop, the walk and the face walk through a cell policy
  (`cuts(v)`, `make_vertex(a, b, c)`). That saves ~200 lines instead of
  ~450.
  Risk: exactness gets better (fallback cells become exact, so a fallback
  cell never disagrees with its neighbours). Speed: none on CUDA, possibly
  slower CPU tests. Depends on: adaptive, memory (ring pool).
- **C1c. The warp kernel records face rings.** In the warp face loop, lane
  l already walks plane l around its vertices: at each step write
  `c.neighbour[byte(corner, (at + 2) % 3)]`. That is the same plane order as
  the per-thread kernel: `adjacent[(at + 2) % 3]` crosses the edge (last,
  plane). Sizes: each lane counts 2 + length for its owned planes, an
  `exclusive_scan` gives offsets, and lane 0 calls `claim_rings` (memory
  branch pool) and broadcasts the block. Then `construct_warp` no longer
  sends ring requests to the thread kernel, and on CUDA the start becomes
  warp + rings, then `from_rings`, then exact check and patch.
  Expected: clipping for the start 340 ms down to ~80-100 ms at 2.1M
  jittered (warp ~30 M cells/s after cuts), to be measured. Overflow
  cells go to the exact kernel, which writes the same pool format.
  Rings should cover *all* faces, including faces below the sliver
  area (topology, not geometry), as the exact kernel does. Then
  `from_rings` guesses right more often on near-degenerate input; check the
  patched counts of the start test.
  Adds ~25 lines and removes ~10. Depends on: cuts (new face output),
  memory (pool). The cuts note says the face output is 21 % of jittered
  warp cycles; see C1d.
- **C1d. (Decision D1) Clipping output = status, volume, ring pool.** The
  hydro decision is that faces come from the tetrahedra (`tet_mesh::faces`),
  not from clipping. Nothing in the pipeline reads `Cells::area`,
  `face_centroid`, `centroid` or the `[n][32]` `neighbour` array; only
  `check_cells` and the bench do. Dropping them removes 1,664 of 1,792
  B/cell of the plain rebuild output (an open item of the memory note),
  the per-face centroid moments and the nine warp sums in the warp face
  output, `widen_faces` and `max_owned_faces` (the pool has no 32-face
  limit, which also removes the README's ">32 owned faces" limitation).
  Keep `volume` (8 B/cell) as the independent reference for tests, and
  keep `closure`/`work` as optional diagnostics. Tests that need face
  geometry move to the mesh test on `tet_mesh::faces` (C6).
  Saves ~60 library lines. Risk: none to exactness. Speed: the warp
  rebuild gets faster; "rebuild" then means rings, so the headline
  rebuild rate is no longer comparable with earlier notes (give both once).

## C2. Drop `Real`

Only double is used (fa6b61c removed float from the bench). `Real`
appears in `Vec3<Real>`, `convert<>`, `Polyhedron<Real, ...>`,
`construct<Real>`, `construct_warp<Real>`, `epsilon_v<Real>`, the warp
`Polyhedron<Real>` and `Kernel<Real, ...>`. Make `Vec3` a plain double struct
in one small header together with `wrap` (tet_mesh uses `shell_voronoi::Vec3`
today). The cuts branch's float normals stay as plain float arrays inside the
warp `Polyhedron`. Remove `check_cells(..., bool is_double, ...)` too.
Saves ~30 lines, plus every `<double>` at call sites. Risk: none (the
double instantiation is unchanged). Do it with C1b, which deletes most
of the uses. Depends on: cuts, adaptive.

## C3. tet_flips (810 lines)

What it holds: the host `Mesh`; `replace`; local Bowyer-Watson
(`delaunay`, `stars`, `vertices_of`, `rebuild`); a host flip planner
inside `repair(Mesh&)`; `failing` (an O(T) oracle used only by tests and
bench); `to_host`; `finish_everywhere`; `stuck_region`; `finish`.

- **C3a. Delete `finish_everywhere`** (~50 lines) once an instrumented
  run confirms `closed` is never false: ctest, plus `voronoi_bench step`
  at 0.1 and 0.3 spacings on jittered, uniform, lattice, wave, sc@1e-6 and
  shells@1e-9 at 262k (argument above). Replace it with a `throw` (logic
  error). With it goes the only place that sets `touched_entries = -1`
  for a reason other than overflow. After memory's growth the touched list
  cannot overflow either, so remove the -1 mode: `circumcentres(count,
  only)` and `update_face_rings(touched_list)` keep only the listed path
  (`from_list`, `listed` branches), ~15 lines. Move `to_host` and `failing`
  to `support.hpp` (they are oracles; ~40 lines leave the library).
  Depends on: speed + fix (finish fix).
- **C3b. One flip planner for device and host.** `tet_repair::detail::plan`
  and the host loop in `tet_flips::repair` encode the same 2->3 / 3->2 rules.
  The only difference: the host tries the next candidate when one does
  not close its cavity, while the device gives up (stuck code -2).
  Move the `closes` check into `plan`'s candidate loop (2->3, then each
  3->2 edge, first that closes wins). The device then also falls through,
  and the host loop calls `plan` on its `Mesh` (already a template `M`).
  Removes ~80 lines (host flip code plus the host `closes` wrapper).
  Risk: exactness unchanged, since every flip is still decided by exact
  predicates and checked by `closes`. Fewer -2 stuck entries on the device.
  Measure `plan` registers (132-152 today) and repair rounds at 0.03 and
  0.3. Depends on: memory (packed `Plan`).
- **C3c. (Decision D2, after C1c and C5) A rebuild guard instead of the
  host.** With rings from the warp kernel, an exact full rebuild at 2.1M
  should cost about 80-100 (clip) + 50 (`from_rings`) + 7 (check) ms ≈
  150 ms. The host fallback costs 139 / 353 ms per step at 0.1 / 0.3
  spacings and 7-80 s on the first step from a degenerate start. If the
  measured rebuild is not slower than the host fallback where it matters,
  `update()` rebuilds when the device repair leaves stuck entries, and
  tet_flips goes entirely (~650 lines after C3a/b; `failing`/`to_host`
  stay in support). Until it is measured, keep tet_flips: local
  Bowyer-Watson is the only thing that repairs an unflippable triangle
  locally.
- **C3d.** `region_seeds` and `region_recheck` in `finish` share a body:
  one device helper `mark_stuck(state, adjacent, i)`. ~8 lines.

## C4. Duplicated helpers

| helper | copies today | where it goes | lines saved |
|---|---|---|---|
| snap kernel | tet_start::snap, tet_repair::detail::snap (box bug) | C0 | 10 |
| 128-bit cross product and exact circumcentre numerator (lift·bc + ...) | tet_start::set_vertex, tet_mesh::circumcentre (`cross128`) | exact_predicates `cross`, `circumcentre_numerator`; the test oracles keep their own (independence) | 15 |
| next tetrahedron around an edge | walk_edge, edge_face, plan (3-ring), host repair (3-ring) | `next_around_edge(m, current, before, i, j)` in tet_mesh | 20 |
| outer faces of a cavity (sorted key, outer tet, back index) | closes, the apply kernel (and the host `replace` with a map) | `outer_faces(m, old, olds, ...)` | 20 |
| edge representatives around changed tetrahedra | region_edges kernel, finish_everywhere loop | removed by C3a | (C3a) |
| clipping constants (`max_planes`, `big_*`, `box_planes`, `ring_buffer`) | shell_voronoi and tet_start::detail | removed by C1b | (C1) |
| start cube, compact_planes, hole closing, Candidate + insertion sort, home cell, ring walk, face walk | thread kernel and exact_cells | removed by C1a/b | (C1) |
| local Delaunay check in double, `tet_mesh::check` | only bench and mesh test; `tet_start::check` is the exact one | delete; tests and bench use `tet_start::check` | 35 |
| `tet_mesh::Points` alias | unused | delete | 2 |
| `int ring[65]`, `steps > 64` | walk_edge, edge_face, finish, finish_everywhere | `constexpr int max_ring_length = 64` | 0 |

Risk: none (same arithmetic). Do them in one commit per row after C1/C3,
so their diffs do not collide with the merges.

## C5. One mesh class for the hydro code (Decision D3: particle ids)

Today the pipeline is chained by hand three times: `support::MovingMesh`
(tests), `voronoi_bench step` (start block plus loop), and `support::start_mesh`.
`MovingMesh` is already nearly the class; it belongs in the library.

Where: `src/voronoi_construct/voronoi_mesh.hpp`, namespace `voronoi`. It is
the only header the hydro code includes.

```cpp
namespace voronoi {
template <class ExecSpace = Kokkos::DefaultExecutionSpace>
class Mesh {
public:
    using Memory = typename ExecSpace::memory_space;
    Mesh(const ExecSpace& exec, double box);
    // New positions of all particles (particle order, any values in [0, box)).
    // Snaps them to the 2^30 grid, then repairs the persistent mesh or
    // rebuilds it (first call, n changed, or the repair cannot finish),
    // and updates faces and volumes. Exact topology either way.
    Stats update(const Kokkos::View<const double* [3], Memory>& x, Timings* timings = nullptr);
    // Faces, each once, owner < neighbour (particle ids); area vector owner ->
    // neighbour; centroid relative to the owner's (snapped) position.
    int face_count() const;
    Kokkos::View<const int*, Memory> owner() const, neighbour() const;
    Kokkos::View<const double* [3], Memory> area() const, face_centroid() const;
    Kokkos::View<const double*, Memory> volume() const;
    // The snapped positions the geometry was computed from (padded, 32 B).
    Kokkos::View<const double* [4], Kokkos::LayoutRight, Memory> positions() const;
};
struct Stats { bool rebuilt; long long flips; int stuck; int faces; /* host or patch counts */ };
}
```

Inside `update`: one kernel snaps the input into both the integer points
and the padded double positions (it replaces `pad` plus the separate snap,
one kernel fewer per step, and removes the "positions must sit on the
grid" limitation from the API). Then the first call or a forced rebuild
runs: cell list, clipping with rings, `tet_start::build`, `prepare`, walk
all faces. Otherwise: `move_screened`, `repair`, then `finish` (or the
rebuild guard, D2) if anything is stuck. Then `circumcentres` of the
listed tetrahedra, `update_face_rings`, `faces`. Capacities grow inside
(memory branch). `Timings` is a measurement hook for the bench: phases are
fenced only when it is given. Hidden: `CellList`, `Stencil`, `Cells`,
`tet_mesh::Mesh`, `State`, `FaceRings`, `Geometry`.

**Particle ids (D3).** Today the mesh numbers particles by slots of the
starting cell list. The bench and tests renumber the input
(`in_slot_order`) to hide this, and a rebuild would renumber again. The
hydro owns per-particle state, so the class must speak particle ids.
Proposal: the clipping kernels write `order(q)` into rings and into row
`order(t)`, and the exact kernel uses particle ids for the perturbation.
After that, `from_rings`, `check`, `repair` and `faces` all work in
particle ids on the user's positions. Every exact tie-break then uses the
same ids at start and repair (with a translated slot mesh they would not,
and degenerate starts would flip on step one). Cost: one gathered int per
ring entry in the clipping, measured in C1c. Risk: on degenerate input the
perturbation order changes, so the triangulation of cospherical sets
changes (it is still the unique perturbed Delaunay one); the tests define
this.

Lines: library +~150 (class), tests and bench −~80 (`MovingMesh`,
`start_mesh`, the bench's hand chain). Depends on: all merges, C0, C1c.
Later, for the hydro update loop (b): an optional per-cell face list (CSR),
computed on demand, and cell centroids for stage 3 regularisation. Not now.

## C6. Tests and bench

- `support.hpp` (431 lines) mixes inputs (`make_points`, `Flow`), bench
  timing (`median_ms`: move to the bench), clipping checks (`check_cells`),
  references (`clipped`, `delaunay_neighbours`) and the pipeline
  (`MovingMesh`, `start_mesh`, `cells_with_rings`; these go to the class).
  `check.hpp` (26 lines) can stay.
- The repair test's per-step comparison and `voronoi_bench step --verify`
  are the same code (neighbour sets, faces, volumes, total). Make it one
  `support::compare_with_rebuild(mesh, x)` returning a verdict. ~45 lines.
- Move the start test's brute-force oracle (triangulation of the box,
  empty circumspheres, exact) to `support::delaunay_oracle`. The repair
  test then specifies "after every step the mesh *is* the Delaunay
  tetrahedralization" with the same oracle as the start, instead of
  `failing() == 0` plus neighbour sets from (inexact) clipping. Keep the
  volume comparison with clipping as the geometry check. The bench's
  `report_adjacency` (~25 lines) becomes the oracle's adjacency part.
- `clipping_test`: with C1 it compares the warp kernel with the exact
  kernel (cells, rings, volumes). On CPU, where only the exact kernel runs,
  it checks the exact kernel against the oracle checks of `check_cells`
  (certified, volumes fill the box, rings consistent). The Morton part is
  already gone with the adaptive branch, which adds halo. With D1, the
  face-centroid-on-bisector and closure checks move to `mesh_test` on
  `tet_mesh::faces`, where the product geometry is.
- `mesh_test` keeps `from_rings` against the host construction, adjacency,
  edge representatives, walked rings and the exact sliver centre. Its
  `tet_mesh::check` call becomes `tet_start::check` (C4).
- New CTest `voronoi_mesh`: the class from off-grid positions in a box
  of side 2 (first call rebuilds, later calls repair, a forced large move
  rebuilds). Faces must close every cell, volumes sum to box^3 to
  rounding, the oracle must hold, and owner/neighbour must be particle ids
  (a permuted input permutes the output). This is the hydro's contract.
- Bench: `rebuild` variants `warp` and `exact` (substring selection
  stays); `step` uses the class with `Timings`; keep `--memory`,
  `--verify` and `--debug`; the start block keeps per-kernel timings
  (clip, `from_rings`, `tet_start::build`, centres, faces, exact check).
- Tests + bench now ~1,321 lines (~1,480 after the merges). After C6:
  ~1,450 (the oracle moves rather than shrinks; the new class test adds
  ~60).

## C7. Naming, comments, dead parameters

Mechanical, no behaviour change; do it early (it shrinks later diffs)
except the renames at the end.

- `tet_repair::State::counters(0..8)` are magic indices documented in a
  comment: `enum Counter { work, stuck, freed, listed, pops, growth,
  flips23, flips32, touched }`. `Plan::kind` (0, 2, 3, -1) and stuck codes
  (k, -1 inverted, -2 rejected) become enums. Used in tet_repair,
  tet_flips and the bench's `report_stuck`.
- Dead or single-valued parameters: `check_cells(is_double)` (C2),
  `finish(..., attempts = 2)` (never passed; make it a constant),
  `circumcentres(count = -1, only = {})` with two modes (C3a), `Pass`
  (C1b), `tet_mesh::Points` (C4).
- `from_rings` names a local view `tet_start`, the same as the namespace
  `tet_start`: rename it `first_tet`.
- Stale comments: tet_mesh's header lists "3. a check" (the double check,
  C4); `Cells::rings` says "only the thread kernel records rings"; the warp
  header says overflow cells go "to the per-thread kernel"; the README
  module table and pipeline text. Fix each with the change that makes it
  stale.
- `move_screened` borrows `s.freed` as the sliver list ("free until the
  repair starts"). Give it a named alias (`slivers`) in `State`, or a
  comment at the declaration.
- The warp kernel's two instantiations (adaptive / base level only) are
  worth +0.7 % on uniform input. Re-measure after cuts; if within noise,
  keep one (~15 lines and half the compile time of the heaviest kernel).
  Owner's call: speed first.
- Renames (last, one commit each, after all merges): the directory is
  `neighbour_search`, the file and namespace `neighbor_search`, and the code
  says "neighbour" everywhere else; pick "neighbour". `shell_voronoi`
  (there are no shells after the adaptive walk): consider `clipping`.
  Two include directories for nine headers: consider one `src/voronoi/`.

## C8. README and test documentation (last, after the code changes)

**C8a. README rewrite** to match the merged and cleaned library:
- Architecture and pipeline in the order the data flows: adaptive cell list
  (Morton-sorted implicit octree, a level per particle), warp clipping with
  face rings (exact per-thread kernel for the few overflow cells and on
  non-CUDA backends), exact start (`tet_start`: `from_rings`, exact check,
  exact-clipping patch), persistent tetrahedra with GPU flip repair,
  in-place face rings, local host fallback (or the rebuild guard, if D2).
  One table, one job per header.
- The mesh class (C5) as the hydro interface: the calls the hydro code
  uses, what it guarantees (exact topology, owner < neighbour, particle
  ids, snapping inside), and what it hides.
- One table of current A100 numbers (rebuild jittered, uniform, clustered,
  halo; exact start; step at 0.03 / 0.1 / 0.3 spacings; memory peak and the
  largest mesh on 40 GB), each row with its job ID and commit. The numbers
  come from the step-9 job of the order below, not copied from the branch
  notes, which were measured on different bases.
- Limitations, rewritten: drop what the merges fixed (32 owned faces if
  D1, clustered slowness), keep what is still open.
- Build, test and run (Raven CUDA and OpenMP, CI), plus `voronoi_bench`
  usage.

**C8b. Test documentation: a new `TESTING.md`, plus a short table in the
README** (one line per CTest, linking to TESTING.md). A separate file reads
better: the per-test detail (oracles, tolerances, PASS criteria, run times,
job script) would double the README's length and is only needed by whoever
changes the code. TESTING.md covers:
- Each CTest specification, what it checks and why: `exact_predicates`,
  `clipping`, `mesh`, `start`, `repair`, the new `voronoi_mesh` (C6), and
  any regression tests added for the wave step-1 and clustered
  missing-face bugs (input, n, step, and the failure each one pins).
- The oracles: which are brute force (the start/Delaunay oracle,
  O(tetrahedra x particles); the `check_cells` centroid sample, about
  2.5e8 distances; `failing`; `clipped` as reference), at which n (4096 in
  CTest), and that brute force exists only in tests and the bench, never in
  the library.
- CPU run time of each test (OpenMP, 1 thread; today about 75 s in all).
- The A100 job script (`scripts/bench_a100.sh`, or a dedicated
  verification script): what it runs (ctest, rebuild checks, `step
  --verify`, `--memory`) and how to read its output.
- What PASS means, with the numbers: rebuild checks (every cell certified,
  volume sum within 1e-12 of the box, closure <= 1e-12, faces = 2 x owned,
  face centroids on the bisectors within 1e-9 relative); `step --verify`
  (no failing triangle, no missing face, extra faces below 1e-9
  spacings^2, relative volume difference < 1e-10); start (oracle clean,
  `Stats::exact`); the known expected FAIL (uniform faces = 2 x owned of
  clipping alone, if still present after C1d).

Order: after all code steps (the last step below), so both describe the
final code. Lines: README about the same length; TESTING.md ~150 lines
(documentation, outside the code count).

## Order

0. Merge adaptive (with C1a, the shared walk, as the tet_start
   resolution), cuts, memory, speed + fix (one repair growth path).
1. C0 snap and box fix, with box != 1 tests.
2. C7 mechanical part (enums, dead parameters, stale comments).
3. C1b gate measurement, then the thread kernel removal, C2 `Real`, and C1d
   if D1 is accepted.
4. C1c rings in the warp kernel; the start on CUDA uses the warp kernel.
5. C3a, C3b, C3d; C4 rows.
6. C5 mesh class (with D3 particle ids); `MovingMesh` removed.
7. C6 tests and bench on the class and the shared oracle.
8. Measure the rebuild guard against the host fallback (D2); delete
   tet_flips if it wins.
9. Renames; a final A100 job (numbers with job IDs) and a note with
   before/after.
10. C8a README rewrite, C8b TESTING.md and the README's test table.

Every step: ctest on CPU (OpenMP, 1 thread) and on the A100, clang-tidy,
and interleaved A100 before/after in one job. Rebuild jittered, uniform,
clustered and halo at 2.1M; step at 0.03 and 0.3 at 2.1M;
`step 262144 jittered 0.3 10 --verify`; `--memory` peak.

## Line count

| | lines |
|---|---|
| library now (fa6b61c) | 4,208 |
| after the four merges (estimate) | ~4,700 |
| C1 (walk, exact kernel only, rings in warp) | −450 |
| C1d (output = status, volume, rings) | −60 |
| C2 `Real` | −30 |
| C3a/b/d (and `to_host`/`failing` to support) | −190 |
| C4 helpers | −100 |
| C0, C7 | −20 |
| C5 mesh class | +150 |
| **library after the plan** | **~4,000** |
| with D2 (rebuild guard, tet_flips deleted) | ~3,400 |
| tests + bench (now 1,321; ~1,480 after merges) | ~1,450 |

## Decisions for the owner

- **D1**: clipping outputs status, volume and rings only; face geometry
  comes from the tetrahedra (C1d).
- **D2**: rebuild guard instead of the host fallback, decided by the
  measurement in step 8 (C3c).
- **D3**: the mesh speaks particle ids; perturbation by particle id (C5).
- Keep or drop the warp kernel's base-level instantiation (+0.7 %).
- Renames: `neighbour_search`, `shell_voronoi` -> `clipping`, one source
  directory.
