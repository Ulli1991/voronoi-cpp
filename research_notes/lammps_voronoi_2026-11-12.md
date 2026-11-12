# Can voronoi-cpp replace voro++ in LAMMPS? (2026-11-12)

A feasibility scout: research and measurement only, no change to the library. LAMMPS would be the atomistic
application of the CPC paper. Driver, inputs and job scripts: `scripts/lammps_scout/`.

**Verdict.** Yes for the common case, and it is a good application for the paper. On a periodic orthogonal box
on one GPU, voronoi-cpp gives the same per-atom output as `compute voronoi/atom`. Face counts agree on every atom at
256,000 atoms and on all but 4 of 2,048,000 (by one sliver face); volumes agree to 1.6e-7. One A100 runs 3.6 to 5.9 times faster than a full 72-rank CPU node
running voro++ when it builds the mesh from scratch, and 11 to 15 times faster when it repairs the mesh 10 MD
steps after the last call. Against one core it is 170 to 540 times faster. A first `compute voronoi/atom/kk` with volume, face
count, surface, `face_threshold`, `only_group` and `neighbors` needs only glue code in LAMMPS, no library
change. Full replacement is far off. voro++ in LAMMPS also does radical (power) cells, triclinic and
non-periodic boxes and any MPI decomposition. voronoi-cpp has none of these. Changing boxes (NPT, `fix deform`)
also need a library feature before the persistent mesh pays off in the runs most MD users do.

## 1. How LAMMPS calls voro++ (stable, 30 Sep 2026 Update 1, `098ffde`)

Read: `src/VORONOI/compute_voronoi_atom.{cpp,h}`, `doc/src/compute_voronoi_atom.rst`, `cmake/Modules/Packages/VORONOI.cmake`.

- **Container.** On every invocation each MPI rank builds a new non-periodic `voro::container` (or
  `container_poly` with `radius`). It spans its subdomain plus the ghost cutoff (`comm->cutghost`) plus 0.01.
  A non-periodic dimension is clipped to the box. The blocks are sized for about 8 atoms each.
  Every local and ghost atom is `put` into it, or only the group's atoms with `only_group`.
- **Periodicity** comes only from LAMMPS ghost atoms; voro++'s own periodic flags are always false. Cells are
  right only if no atom beyond the ghost cutoff could cut them. The docs state this assumption, and nothing
  checks it. A cell beside an empty region ends at the container wall, which gives an "external face" (neighbour
  tag 0 in the `neighbors` output).
- **Triclinic.** The ghost region is defined in fractional (lamda) coordinates. `domain->bbox` embeds it in an
  orthogonal voro++ box, so a triclinic box costs nothing extra in the compute.
- **Every cell is computed, ghosts included.** `c_loop_all` runs `compute_cell` on every atom in the container,
  and `processCell` then drops the ghosts. In the runs below there were 19,586 ghosts for 28,444 local atoms on
  each of 72 ranks, so 69 % of the cells computed were thrown away. On one rank it was 14 % (280,734 ghosts for
  2,048,000 atoms).
- **When it runs.** `compute_peratom` runs whenever a consumer asks: a dump, a thermo reduce,
  `fix ave/atom`, or a variable. Every call builds from scratch. With `occupation`, the cells are built once on
  the first call and kept. Later calls locate each atom in the stored cells with `find_voronoi_cell`, then do an
  `MPI_Allreduce` over an array of length `natoms`.
- **MPI.** There is no communication beyond the ghost exchange, except a forward comm of the radius and the
  reductions for the `edge_histo` vector and for `occupation`.
- **Build.** The CMake option `DOWNLOAD_VORO` (default when no voro++ is found) fetches voro++ 0.4.6 from the
  LAMMPS third-party mirror (SHA-256 pinned). It applies two patches (Makefile, and an FMA round-off fix for
  `container_poly`) and builds `libvoro++.a` with the LAMMPS compiler flags.

## 2. Feature map

"Exists": the library returns it. "Glue": code in the LAMMPS compute only. "Library": needs a new
feature in voronoi-cpp.

| LAMMPS keyword / output | voronoi-cpp | Status |
|---|---|---|
| col 1 volume | `volume()` after `update_cells()` | exists |
| col 2 face count | `cell_face_start()` differences count Delaunay edges, including zero-area faces on exact ties | glue: count faces with \|`area()`\| > 0 (section 5) |
| `face_threshold` | \|`area()`\| per face | glue |
| `surface all` (col 3) | sum of \|`area()`\| over the cell's faces | glue |
| `surface sgroup` | neighbour id per face (`owner()`/`neighbour()`) and the LAMMPS mask | glue |
| `neighbors yes` (local array: i tag, j tag, area) | faces stored once, by owner | glue: write two rows per face, map ids to tags; external faces (tag 0) never occur when periodic |
| `only_group` | build the mesh on the group's atoms only | glue (a dynamic group changes n, which costs a rebuild) |
| `edge_histo` (global vector) | a face's vertex count is the ring length of its Delaunay edge; rings are internal (`face_rings()` is measurement-build only) | library (small): expose the face rings. On exact ties, coincident circumcentres need merging, as voro++'s tolerance does |
| `edge_threshold` | edge lengths from circumcentre pairs around the ring | library (small), with the item above |
| `radius` (radical/power cells) | none | library (large): weighted exact predicates, power-plane clipping, hidden (empty) cells, weighted flips |
| `occupation` | none: needs "which stored cell holds this point", i.e. the nearest stored generator | library (small to medium): a nearest-generator query on the cell list; or glue with LAMMPS binning |
| periodic orthogonal, any three sides | `Mesh<3>(exec, Box(lx, ly, lz))` | exists (box at least about 6 atoms across the shortest side, #31) |
| 2D (`dimension 2`) | `Mesh<2>` gives areas; LAMMPS reports columnar volumes = area x Lz | glue: better than voro++'s 3D columns, which need equal z |
| triclinic periodic | none | library (medium to large): snap with tilts that are whole grid steps so periodic images stay integer translations; triclinic minimum image, cell list and tiles |
| non-periodic / mixed (`f`, `s`, `m`) | none (only 1D has walls) | library (medium to large): walls by mirror ghosts (P4) give a cell ending at the box face, which is what voro++'s container wall gives |
| changing box (NPT, `fix deform`, `box/relax`) | the box is fixed at construction | library (small): `update(x, box)`, re-snap and repair (moderate anisotropic changes are just motion to the repair); without it, glue makes a new `Mesh` and rebuilds |
| MPI ranks with ghosts | none (one GPU; multi-GPU is roadmap item 6) | first version: gather positions to one rank's GPU. Proper: library (medium) for a bounded `clip(x_local+ghost, owned)` that certifies each owned cell against the ghost cutoff (and refuses if 2R reaches past it, which voro++ never checks); persistent distributed mesh: roadmap |
| atom count changes (deposit, evaporate, `delete_atoms`) | a new n rebuilds | exists (#25 insert/remove would make it cheaper) |
| peratom array / global vector / local array | device arrays | glue: DualView, `modify<Device>()` and `sync_host()` (section 4) |

## 3. The minimal first version

Scope: periodic orthogonal box, a constant box (NVT, NVE), one GPU, `compute voronoi/atom/kk` with columns 1 to 3,
`face_threshold`, `surface`, `only_group` and `neighbors`. Refuse `radius`, `edge_histo`, `edge_threshold`,
`occupation`, triclinic, non-periodic, more than one MPI rank, and a changing box (or rebuild when the box
changes). No library change: everything above marked "exists" or "glue".

## 4. A KOKKOS compute that keeps the mesh

How the KOKKOS package writes computes (read `compute_coord_atom_kokkos.{h,cpp}`, `kokkos_type.h`, `atom_kokkos.h`):
the class is templated on `DeviceType` (`LMPDeviceType` = `Kokkos::DefaultExecutionSpace`, or `LMPHostType`
for `/kk/host`) and derives from the plain compute. The constructor sets `kokkosable = 1`, `atomKK`,
`execution_space` and `datamask_read/modify`. `compute_peratom()` calls `atomKK->sync(execution_space,
X_MASK|...)`, takes `atomKK->k_x.view<DeviceType>()` (a `TransformView<KK_FLOAT*[3], double*[3], LayoutRight>`;
`KK_FLOAT` is double unless built single or mixed). It runs `parallel_for` with a tag functor and `copymode = 1`,
and the output is a DualView from `memoryKK->create_kokkos(k_array, array, nmax, ncol)` with `array_atom` set to
its host side. It ends with `k_array.modify<DeviceType>(); k_array.sync_host();` because most consumers (dump,
reduce) read the host.

A sketch of `ComputeVoronoiAtomKokkos<DeviceType> : public ComputeVoronoi`:

```cpp
std::unique_ptr<voronoi::Mesh<3, ExecSpace>> mesh;   // kept across invocations
Kokkos::View<double*[3], LayoutRight, Mem> xs;       // positions by tag - 1, wrapped into [0, L)
double box_used[3];                                  // prd of the mesh's box

void compute_peratom() {
  atomKK->sync(execution_space, X_MASK | TAG_MASK | MASK_MASK);
  // first version: comm->nprocs == 1, tags 1..natoms (atom->map_tag_max == natoms), else error->all
  if (!mesh || box changed) mesh = make_unique<Mesh>(exec, Box(prd[0], prd[1], prd[2]));
  parallel_for(nlocal, i -> s = tag(i) - 1; xs(s, a) = wrap(x(i, a) - boxlo[a], prd[a]));
  try { mesh->update(xs); mesh->update_cells(); }
  catch (std::exception& e) { error->one(FLERR, e.what()); }  // coincident atoms, cells out of reach
  parallel_for(nlocal, i -> s = tag(i) - 1;
               d_voro(i, 0) = volume(s);
               d_voro(i, 1) = faces of s with |area| > fthresh;
               d_voro(i, 2) = surface);                  // group / sgroup masks as in processCell
  k_voro.modify<DeviceType>(); k_voro.sync_host();
  if (faces_flag) { count rows, scan, fill 2 rows per face (tags), DualView, sync_host; size_local_rows = n; }
}
```

Points that matter:
- **Index by tag, not by local index.** LAMMPS reorders local atoms (`atom_modify sort`, default every 1000
  steps, and on every exchange). The mesh needs "particle i = index i" from one call to the next, so the tag-1
  array gives the persistent mesh its identity. Positions between reneighborings can lie up to skin/2 outside
  the box, so they are wrapped in the scatter kernel.
- **Persistence pays only between frequent calls.** Measured below, 10 MD steps between calls (0.05 tau) repair
  2 to 3 times faster than a build. After 30 steps the solid still repairs, at 1 to 1.35 times the cost of a build. The
  liquid at 2M atoms falls back to a rebuild every time (stuck triangles, `Report::rebuilt`), which costs repair
  plus build. A `rebuild_every` keyword, or a guard on the largest displacement since the last call (LAMMPS
  tracks this for the neighbour list), should choose rebuild directly. Analysis computes usually run every 100
  to 1000 steps, so the first version should default to rebuild and make persistence an option.
- `occupation` is the one keyword that already keeps state, so it is the natural home for a persistent reference mesh.
- `/kk/host` would give multi-threaded CPU Voronoi for free (Kokkos OpenMP), which LAMMPS lacks (voro++ runs on MPI ranks only).

**Kokkos version.** LAMMPS bundles Kokkos 5.2.1 (`lib/kokkos`), and with `EXTERNAL_KOKKOS` it requires
`find_package(Kokkos 5.2.1)`. The KOKKOS package also forces C++20. voronoi-cpp is tested on 5.0.2 (CI) and
5.0.99 (Raven). Built against LAMMPS's own 5.2.1 (Serial + OpenMP, gcc 14.1, C++20), the scout driver, which
includes the whole of `voronoi_mesh.hpp`, compiles with no error or warning. CUDA against 5.2.1 is not
checked yet. Since the library is header-only, it uses whatever Kokkos LAMMPS uses; there is no ABI to match.

**Build-system integration.** voronoi-cpp is header-only, like Eigen, which `MACHDYN.cmake` downloads with
`ExternalProject_Add` and a pinned SHA-256. Add to `VORONOI.cmake`: when `PKG_KOKKOS` is on,
`DOWNLOAD_VORONOI_CPP` (tarball of a tagged release, SHA-256) or `find_package(voronoi_cpp)`, then add the
two include directories to `lammps`. KOKKOS styles that depend on another package are installed only with
that package (as `pair_eam_kokkos` needs MANYBODY), so `compute_voronoi_atom_kokkos.*` would live in
`src/KOKKOS/` and need VORONOI. voro++ stays for the CPU compute. One caveat: the mesh headers are heavy under
nvcc, so the one translation unit that instantiates `Mesh<3, LMPDeviceType>` will add compile time to a
KOKKOS CUDA build (minutes at -j2 for the driver here).

## 5. Exactness: ties and rounding

Same atom positions in both: LAMMPS dumps at `%.17g`, sorted by id; voronoi-cpp reads them back
(`compare.py`).

| State | Atoms | Face count equal | Volume rel. diff (max / median) |
|---|---|---|---|
| LJ fcc solid, step 0 / 50 | 256,000 | 100 % / 100 % | 6.1e-8 / 9.2e-9 |
| LJ liquid, step 0 / 50 | 256,000 | 100 % / 100 % | 7.4e-8 / 1.0e-8 |
| LJ fcc solid, step 0 / 50 | 2,048,000 | 100 % / 4 atoms differ by one face | 1.3e-7 / 1.8e-8 |
| LJ liquid, step 0 / 50 | 2,048,000 | 4 atoms differ by one face / 100 % | 1.6e-7 / 2.1e-8 |

The step-50 meshes are the persistent mesh after three repairs (0 to 10, 10 to 40, 40 to 50), so a repaired mesh
gives the same answer as voro++ too. The volume differences are voronoi-cpp's snapping: positions move to a grid of
2^30 steps (5.8e-8 sigma at 62.5 sigma, 1.2e-7 at 125 sigma), which is the stated 4e-8 / h. Both codes count
faces down to the smallest. Thermal states have faces below 1e-12 (V/N)^(2/3), and voro++ reports them too. The
8 atoms that differ at 2M are such slivers. voronoi-cpp is exact for the snapped positions; voro++ decides
with a floating tolerance. Neither is exact for the unsnapped doubles, so which one is right cannot be told here.

**Perfect fcc lattices (exact ties).** Each octahedral hole has 6 cospherical atoms, so the Delaunay
tetrahedralization is not unique there.

| Lattice | voro++ faces | voronoi-cpp: all faces (Delaunay degree) | area > 0 | area > 1e-12 a | volumes |
|---|---|---|---|---|---|
| 32³ cells (131,072 atoms; half spacing = 2^24 grid steps) | 12 for every atom | mean 14.000, 12 to 18 | 12 for every atom | 12 | agree to 5e-14 |
| 40³ cells (256,000 atoms; half spacing not a whole number of steps) | 12 for every atom | mean 14.000, 12 to 18 | mean 13.44, 12 to 15 | 12 | agree to 6.7e-8 |

- voro++ gives the rhombic dodecahedron (12 faces) on both. LAMMPS lattice positions are already rounded
  (a = (4/rho)^(1/3)), and voro++'s tolerance absorbs this.
- voronoi-cpp stores one face per Delaunay edge (faces = cells + tetrahedra, Euler). On a tie, the symbolic
  perturbation splits each octahedron with one diagonal, which is a face of zero area. That gives 2 extra faces
  per atom on average, spread over atoms by id (12 to 18). With a box of 2^k unit cells, snapping keeps the
  lattice exact: the extra faces have area exactly 0, and "area > 0" gives 12 for every atom, like voro++.
- With 40 unit cells the lattice does not sit on the grid. Snapping breaks the ties by rounding instead of
  symbolically. The diagonal faces then get tiny areas, all below 1e-12 (V/N)^(2/3), and 1.44 per atom survive
  "area > 0".
- So the compute must count faces with area > `face_threshold`, default "> 0", never `cell_face_start`
  differences. On a lattice in a box that is not 2^k cells, matching voro++ needs a threshold of about
  1e-12 (V/N)^(2/3). On thermal states that same threshold drops 2 faces in 256,000 that voro++ keeps. One
  default cannot match voro++ everywhere. Document it, or (library, small) let the caller pick the number of
  grid steps per side, e.g. 80 x 2^23 for 40 cells, so that LAMMPS lattices snap exactly.
- **Cost of ties.** A perfect lattice builds at 1.5 M cells/s on the A100, against 9.5 for the thermal solid.
  The rounded clipping cannot settle the ties, so most cells go to the exact path. voro++ is not slower on
  a lattice.

## 6. Timing, like for like

Same states, same atoms, double precision. LJ 12-6, cutoff 2.5 sigma, skin 0.3, dt 0.005 tau, NVT then NVE.
The solid is fcc at rho* = 1.05 and T* = 1.0. Its plateau MSD is 0.018 sigma², a Lindemann ratio of 0.12, so it is
near melting. The liquid is at rho* = 0.8442 and T* = 1.5; it was melted from fcc at T* = 3, and its MSD reaches
11 sigma² in 20 tau. Boxes are 40³ and 80³ fcc unit cells: 256,000 and 2,048,000 atoms.

**CPU (voro++ in LAMMPS).** Job 32232446 on `general`, node ravc4103: 2 x Xeon Platinum 8360Y (72 cores,
2.4 GHz nominal; turbo not pinned, clock not recorded per core). gcc 14.1 `-O3 -march=icelake-server`, Open MPI
5.0.10, LAMMPS 30 Sep 2026 Update 1, voro++ 0.4.6 (LAMMPS download, patched). MPI ranks only, one per core,
`--cpu-bind=cores`; the default 3D processor grid. What is timed: `in.time` runs 5 MD steps with `thermo 1`
reducing `c_v[1]`, so the compute is invoked once per step. The cost is the Output row of LAMMPS's timing
breakdown divided by 5. A second `run 5` without the reduce gives Output below 0.5 ms (72 ranks) and 5 ms (1
rank), so the subtraction does not matter.

**GPU (voronoi-cpp).** Job 32232482 on `gpu1`, node ravg1130: one A100-SXM4-40GB at 1305 MHz (application
clock, sampled every second during the run). Driver 580.178.04, CUDA 13.0, Kokkos 5.0.99, main `5d23b26`
(no library change), and `scripts/lammps_scout/lammps_voronoi.cpp`. What is timed: wall time between fences of
`Mesh::update` or `rebuild` plus `update_cells()`, which gives volumes, the per-cell face lists and the face
areas from which the counts come. The median of 5 repeats is reported. The host-to-device copy of positions (4 ms
at 256,000, 20 ms at 2M, including a host loop) and the per-atom counts are not timed. In a KOKKOS build the
positions are already on the device, and copying 2 columns back is about 1.6 ms at 2M over PCIe 4. "Update
after k steps" means the mesh of step s, repaired to step s + k.

M cells/s = atoms / time of one invocation; time per invocation in brackets.

| System | voro++ 1 core | voro++ 72 ranks | A100 build | A100 update after 10 steps | A100 update after 30 steps |
|---|---|---|---|---|---|
| solid, 256,000 | 0.047 (5.42 s) | 1.62 (158 ms) | 9.5 (26.9 ms) | 23.5 (10.9 ms) | 9.3 (27.6 ms) |
| liquid, 256,000 | 0.043 (5.91 s) | 1.54 (166 ms) | 8.9 (28.8 ms) | 21.9 (11.7 ms) | 5.0 to 8.9 (51 / 29 ms; 3 of 5 rebuilt) |
| solid, 2,048,000 | 0.051 (40.1 s) | 2.30 (891 ms) | 13.2 (155 ms) | 27.3 (74.9 ms) | 9.8 (209 ms) |
| liquid, 2,048,000 | 0.049 (41.4 s) | 2.35 (873 ms) | 8.4 (243 ms) | 26.4 (77.6 ms) | 5.2 (385 ms; all 5 rebuilt) |

A100 against the 72-rank node: a build is 3.6 to 5.9 times faster, an update after 10 steps 11 to 15 times. Against
one core, a build is 170 to 260 times and an update after 10 steps 500 to 540 times faster.

Notes on the numbers:
- **Thermal motion repairs slowly.** An update after 10 MD steps takes 0.6 flips per atom: 1.23M flips at 2M
  atoms, 15 rounds. Our hydro benchmark at 0.1 spacings per step takes 0.1 flips per cell (200k at 2.1M). The
  atoms move independently, while a smooth flow moves neighbours together. So the update reaches 27 M cells/s
  here, against 116 M cells/s for `voronoi_bench step 2097152 jittered 0.1` in the same job. Repair is 57 % of
  the update and geometry 36 %, because so many tetrahedra are new.
- **A build is the full `Mesh` build** (warp clipping, exact start, geometry, cell lists), not clipping alone.
  In the same job, the clipping alone was 28.8 M cells/s on `fcc@0.1` at 2,048,000. The full jittered rebuild
  of `voronoi_bench` was 9.0 M cells/s, the same scale as the LJ builds.
- **The liquid after 30 steps** (0.15 tau, about 0.3 sigma of motion) leaves stuck triangles. At 2M every
  repeat rebuilt; at 256,000, 3 of 5. Whether the device repair gets stuck differs between runs of the same
  input (it did not at 256,000 in the first job, 32232274). With the build, the update then costs 1.6 to 1.8
  times a build alone.
- The first GPU job (32232274, ravg1165) gave the same means with 2 to 10 times the spread from repeat to
  repeat. Only the second job is tabled.
- **voro++ in LAMMPS** is about 21 us per local atom on one core. A standalone voro++ 0.4.6 periodic container
  (its command-line tool, `-p`, same 256,000 positions, including file I/O, on the login node) took 3.6 s,
  against 5.4 s inside LAMMPS. The compute's overhead is the ghost cells it builds and throws away (14 % on one
  rank, 69 % on 72) and the neighbour-tracking cells. On 72 ranks the speedup over one core is 34 times at
  256,000 and 45 times at 2M.

## 7. What full replacement needs, ranked

Effort is one person on this code; "value to others" means users outside LAMMPS (luna-cpp, other codes).

| Item | Effort | Value to LAMMPS users | Value to others | Note |
|---|---|---|---|---|
| Changing box: `update(x, box)` | ~1 week | high (NPT is the default ensemble) | medium (cosmological expansion, shearing boxes) | without it every call rebuilds when the box changes |
| Count faces by area; faces snapped exactly for a chosen number of steps per side | days | medium (lattice output equals voro++) | low | glue for the count; the grid choice is small library work |
| Face rings exposed (`edge_histo`, `edge_threshold`, per-atom Voronoi index <n3,n4,n5,n6>) | ~1 week | medium-high (Voronoi indices are standard for glasses; LAMMPS only has the global histogram) | medium | merge coincident circumcentres on ties |
| Gather to one GPU for many MPI ranks | ~1 week | high (every real LAMMPS run uses ranks) | low | an `MPI_Gatherv` of 24 B/atom: about 48 MB at 2M, then scatter the results |
| `occupation`: nearest stored generator | 1 to 2 weeks | low (point-defect analysis) | medium (point location is generally useful) | |
| Non-periodic and mixed boxes: walls by mirror ghosts (P4) | 3 to 5 weeks | high (slabs, surfaces, nanoparticles) | high (hydro walls) | the cell ends at the box face, as in voro++ |
| Triclinic periodic | 3 to 6 weeks | medium (crystals in their cell, `fix deform` shear) | medium (Lees-Edwards and shearing boxes) | tilts snapped to whole grid steps keep the predicates integer |
| Bounded local clip with ghosts, certified against the ghost cutoff | 2 to 4 weeks | high (keeps LAMMPS's decomposition, no gather) | high (the first step to multi-GPU) | also checks the assumption voro++ leaves to the user |
| Radical (power) tessellation | 6 to 10 weeks | medium-high (granular, colloids, polydisperse) | medium (weighted meshes) | weighted predicates, hidden cells, weighted flips |
| Persistent distributed mesh (multi-GPU) | months | high at scale | high | roadmap item 6 |

## 8. Integration and licence

- LAMMPS is GPL-2. voronoi-cpp is BSD-3, which is GPL-compatible. A GPL-2 LAMMPS binary may link it, and the
  combined binary is distributed under GPL-2. The library itself stays BSD-3. The adapter
  (`compute_voronoi_atom_kokkos.*`) would be contributed to LAMMPS under GPL-2 and live in the LAMMPS tree. No
  LAMMPS code should be copied into voronoi-cpp, which would make that file GPL. voro++ (LBNL modified BSD) is
  linked the same way today.
- Distribution: a tagged voronoi-cpp release tarball, downloaded by LAMMPS CMake with a pinned SHA-256 (the
  voro++ and Eigen pattern), or found with `find_package`. The planned rename to kikkou should happen before
  the first tag LAMMPS pins, so the package name is final.
- Errors: `update()` throws `std::runtime_error` (coincident atoms, cells out of certified reach in very thin or
  dilute boxes) and `std::invalid_argument`. The compute catches them and calls `error->one`. In the dilute case
  voro++ silently returns cells cut at the ghost cutoff.
- No upstream contact was made.

## 9. Effort, roughly

- First version (section 3): 2 to 3 weeks. That covers the compute class (about 600 lines, with the faces local
  array and the tag mapping), CMake download and package dependency, the docs page, tests and a validation run against voro++ like the one above. LAMMPS already
  has `unittest/commands/test_compute_voronoi.cpp` (fcc, bcc and simple-cubic lattices, perturbed lattices,
  `only_group`, `face_threshold`, `surface`, `neighbors`, `occupation`, triclinic) and
  `unittest/force-styles/tests/compute-voronoi_atom.yaml`. Running the same checks on the `/kk` style is a
  ready-made acceptance suite. Its lattices are exact ties: simple cubic has 8 cospherical atoms per cube, so
  counting faces by area is tested hard there.
- Gather for MPI ranks, changing box and face rings on top: another 3 to 4 weeks. That covers most production
  LAMMPS use with `compute voronoi/atom` except triclinic, non-periodic and radical.
- Full replacement (triclinic, walls, radical, distributed): 4 to 6 months, most of it library work that the
  hydro needs as well (walls, multi-GPU).

## Files and jobs

- `scripts/lammps_scout/`: `in.prep` (states), `in.time` (CPU timing), `lammps_voronoi.cpp` + `CMakeLists.txt`
  (A100 driver, standalone build against the headers), `compare.py`, the job scripts `prep.sh`, `time_cpu.sh`,
  `time_gpu.sh` and `time_gpu2.sh`.
- LAMMPS source (read-only clone): `/raven/u/uli/libbench-src/lammps`, stable `098ffde`. CPU build:
  `/raven/u/uli/libbench-src/lammps-build-cpu` (`-DPKG_VORONOI=on -DBUILD_MPI=on -DBUILD_OMP=on`, mpicxx from
  Open MPI 5.0.10, gcc 14.1). Runs and states: `/raven/u/uli/libbench-src/lammps-runs/`.
- Jobs: 32231986 (LAMMPS build, gpudev), 32232088 (states, gpu1, 72 ranks), 32232446 (CPU timing, general),
  32232274 and 32232482 (A100). The scout's final states are LAMMPS dumps of positions with the voro++ columns,
  and voronoi-cpp's per-atom `.bin`, in `lammps-runs/states/`; they are not copied to luna-reference-solutions,
  which holds hydro solutions.
