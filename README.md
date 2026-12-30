# voronoi-cpp

voronoi-cpp computes exact Voronoi tessellations, and their dual Delaunay triangulations, of points in a periodic box on GPUs, in 3D, 2D and 1D (`voronoi::Mesh<D, Exec>`). For every cell it returns the volume, the centroid and the faces with their neighbours, area vectors and centroids; when the points move, it repairs the mesh with exact flips instead of rebuilding it, and the result stays exact. It is a header-only C++17 library on Kokkos: CUDA (validated on an A100 40 GB), plus OpenMP and Serial builds that run the same code.

Uses include mesh generation, neighbour graphs, density estimates, Lloyd relaxation and moving meshes; the finite-volume hydro code [luna-cpp](https://github.com/Ulli1991/luna-cpp) is one application: it builds against this repository's latest `main` by default (fetched at configure time; a fixed commit or a local checkout on request) and takes only the mesh, through `voronoi_library` and `voronoi::Mesh` (this repository contains no solver). The topology is exact, and so is the geometry up to rounding in every box tested, except two fuzz cases not yet explained ([#45](https://github.com/Ulli1991/voronoi-cpp/issues/45)).

The library will be renamed **kikkou** (亀甲, kikkō, the tortoise-shell pattern), namespace `kikkou::`, once the open work has landed. BSD 3-Clause, see [LICENSE](LICENSE).

## Results

One NVIDIA A100 40 GB at 1305 MHz, double precision, periodic unit box, unless stated; CPU rows on one 72-core node (2 × Xeon 8360Y). Every code runs on the same points with the same timing scope; measurements of 12–16 November 2026, some rows older than the latest speed-ups, as the captions say.

1. **Exact on every input.** Topology is decided by exact predicates on positions quantised to integer coordinates on a 2³⁰ grid. Every cell is built on all eight inputs, with median volume errors of 10⁻¹⁵ (at most about 10⁻¹³) against an independent exact reference; the float GPU codes lose up to 20 % of cells on cosmic web and nearly all on surfaces.
2. **Fast full Voronoi cells.** 40.4 M cells/s on jittered points at 128³ with faces, areas, centroids and neighbours, 4–55× faster than the other public libraries on the same GPU; volumes and centroids only, 33 M cells/s, 1.8–3.2× faster than the fastest float GPU codes. On a CPU node it is ahead of multithreaded voro++ on every input.
3. **A persistent moving mesh.** Exact GPU flips repair the mesh at 194–269 M cells/s per step (with per-cell lists and sums) at 256³ when points move 0.1–0.03 spacings per step, 4–16× faster than rebuilding, and each step is checked against a fresh exact build.
4. **Memory.** About 2000 B/cell for the full moving mesh, so 256³ (16.8 M cells) fits on one A100 40 GB.

**Two operations are timed, and they differ by an order of magnitude.** *Building* the mesh from scratch turns a set of points into the complete Voronoi mesh; a simulation does it once at the start (and after a rare failure). The *mesh update* brings an existing mesh up to date after the points moved a little; a simulation does it every time step. It is the cost of the mesh alone (repairing the tetrahedra by flips, recomputing the geometry, the per-cell lists and sums), with no hydrodynamics in it: a code built on the library adds its own solver on top, so that code's cell updates per second (Figs. 13–15 come from such a code) are lower than the mesh-update rates here, and the two must not be compared. On jittered points at 128³ the build runs at about 40 M cells/s and the mesh update at about 160 M cells/s. Figs. 1–9 are about the build, Figs. 10–12 about the mesh update (both this library alone), Figs. 13–15 about a hydrodynamics code using both (they need luna-cpp).

### Building the mesh from scratch

**Fig. 1: Building the mesh.** One 2D example of 96 points, computed by the library's 2D mesh. Panels: 1 quantise positions (inset: one grid cell, much enlarged), 2 Morton cell list, 3 clip one cell, 4 all cells with their face rings, 5 exact Delaunay start, 6 the caller moves the points. All but 6 run on the GPU.

![Building the mesh](paper/figures/fig01_build.png?v=1126b)

**Fig. 2: Integer positions and the Morton cell list (panels 1 and 2 of Fig. 1 in detail).** Everything the build does afterwards works on integers and on one sorted array, and this is where both are made. (a) Each position goes to the grid point below and left of it; drawn with 8 steps across, the code has 2³⁰ per box side. (b) Every point is filed in a grid cell, on a finer grid where the points are dense (800 clustered points; cells of a 32², a 64² and a 128² grid), so that a cell never holds many points. (c) The points are then stored in the order of the Morton curve through those cells (dark: first in memory, light: last). Points close in space are close in memory, and every square of the hierarchy, such as the blue one, is one contiguous run of the array, so the neighbours a cell needs are found by reading a few such runs.

![Integer positions and the Morton cell list](paper/figures/fig02_grid_row.png)

**Fig. 3: Clipping one cell (panel 3 of Fig. 1 in detail).** (a) The start square, a quarter of the box wide on each side of the generator; R is the distance to its farthest corner, and every particle within 2R may still cut the cell. (b) The 3 × 3 grid cells around the home cell, nearest particle first: each bisector cuts off a corner (orange) and R falls. (c) The next rings of grid cells; only particles within 2R are tested, hollow ones were tested and their bisector missed the cell (dashed: the cell after (b)). (d) Certified: no particle is left within 2R (red), the walk stops at the first grid cell 2R away (dashed square), and most particles were never looked at. In (d): blue, the neighbours that give the cell its faces; orange rings, particles tested whose bisector missed the cell; grey rings, particles never tested.

![Clipping one cell](paper/figures/fig03_clipping_row.png)

**Fig. 4: Exact ties (the test behind panel 5 of Fig. 1, and behind every flip of the mesh update).** Because the positions are integers (Fig. 2a), the code can evaluate its geometric tests exactly instead of in floating point. (a) Four grid points exactly on one circle: which diagonal the mesh takes depends on the sign of the in-circle test. In double precision that sign comes out + in one argument order and − in another, inside the rounding error; in exact integers it is 0, a true tie. (b), (c) The rule for a tie: the particle with the lowest id (red) counts as outside the circle of the other three, so the same diagonal is kept from every argument order, on every thread and on host and device alike; with other ids the other diagonal is kept.

![Quantisation and exact ties](paper/figures/fig04_exact_ties_row.png)

**Fig. 5: Test inputs.** Five synthetic inputs and three taken from applications, each as a thin slice with its density contrast. *Cosmic web:* the matter distribution of a cosmological simulation (Zel'dovich approximation from a lattice, CDM spectrum, 100 Mpc/h box, growth factor 0.5), with filaments, walls and voids. *fcc solid:* the atoms of a molecular-dynamics crystal near melting (an fcc lattice with the thermal displacements of a Lennard-Jones solid), where every cell is close to a degenerate, exactly tied configuration. *Surface:* points sampled on closed surfaces (spherical shells and tori, slightly roughened), as in surface meshing and reconstruction, the input the computer-graphics Voronoi codes are built for; in a simulation the same geometry appears as a thin dense shell around an evacuated bubble. Its cells are long needles that reach far into the empty space on both sides, which makes it the hardest input here. Lengths are in units of the mean spacing Δ = L / N^(1/3), the distance between neighbours if the N points filled the box of side L evenly; the bar in each panel is Δ or 8 Δ. Below, the distribution of each point's distance to its nearest neighbour in units of Δ (dotted line: Δ itself): the wider the distribution, the harder the input for every library.

![Test inputs](paper/figures/fig05_inputs.png?v=1126b)

**Fig. 6: Speed of the build against the public libraries.** Every curve is one code building the full mesh (faces, areas, centroids and neighbours for every cell) of about two million points (128³) from scratch, in million cells per second, on each of the eight inputs. Solid lines are GPU codes on one A100; dashed lines are CPU codes on one full node (72 cores). Kikkou appears three times: on the GPU as the plain rebuild (clipping only) and as the exact start (the checked mesh a moving run starts from), and on the CPU node as the rebuild. Codes that return only tetrahedra or neighbours have our face construction added and timed. An open marker means the code misses cells or returns wrong volumes on that input; a missing marker means it crashed or, for Kikkou on the CPU node, was not run on the three application inputs. The GPU codes that return only volumes are compared in Fig. 7. Kikkou's GPU points on surface, and all its exact-start points, are older than the current code: main now builds the surface at 0.29 M cells/s with no cell refused (figure: 0.036), and the exact start at 25 M cells/s on jittered input (figure: 9.5). Split by stage, Kikkou's neighbour search takes under 1 ns per cell, while the k-nearest-neighbour GPU codes spend 20–55 % of their build time finding neighbours.

![Full cells on one A100](paper/figures/fig06_speed_full_cells.png?v=1126b)

**Fig. 7: Build speed against correctness.** Every library at 128³ against an independent exact reference, one point per code and input. (a) Relative volume error of 1000 sampled cells on the five synthetic inputs: the marker is the median, the line reaches the largest error. Most codes have their median at the level of double rounding (10⁻¹⁵), geogram at 10⁻¹² and the two single-precision codes at 10⁻⁵. (b)–(e) The fraction of cells a code fails to return, on the synthetic inputs and on the three application inputs; an open marker means returned volumes are wrong. The grey band holds the codes with no cell missing (spread vertically only to tell them apart). votess crashed on cosmic web and on surface and is not drawn there. The surface points of this work predate the work on issue #60 (rebuild then: 2.3 in 10⁴ cells missing, 0.036 M cells/s); main now certifies every cell there, at 0.29 M cells/s.

![Build speed against correctness](paper/figures/fig07_correctness.png?v=1126b)

**Fig. 8: The build against problem size.** From 32³ to 256³ points on one A100, per input: (a) the plain rebuild, (b) the exact start, (c) the exact start's peak device memory per cell. Panel (b) predates the speed-up of the exact start.

![Build rate and memory against problem size](paper/figures/fig08_build_vs_n.png?v=1126b)

**Fig. 9: Memory.** (a) Device bytes per cell at the peak, by array, for the rebuild, the exact start and the mesh update at 128³. (b) Peak bytes per cell for every GPU code, from the lowest to the highest of the five inputs. One A100 with 40 GB holds 256³ cells below 2384 bytes per cell, 384³ below 706 and 512³ below 298.

![Memory per cell](paper/figures/fig09_memory.png?v=1126b)

### Updating the mesh after the points moved

**Fig. 10: One update of the mesh.** The same example after the points moved (Fig. 1, panel 6). Panels: 1 check: the triangles the motion may have broken (orange), 2 flip: failing edges (red, dashed) replaced by exact flips (green) in rounds, 3 geometry from the dual: circumcentres, then faces, 4 per-cell results summed in a fixed order, 5 fallbacks: a region the flips cannot repair is rebuilt (on the host or the GPU), 6 re-sort along a space-filling curve (3D only, shown in 2D). All on the GPU unless noted.

![One step of the moving mesh](paper/figures/fig10_moving_step.png?v=1126b)

**Fig. 11: Speed of the mesh update (the mesh alone, no solver).** (a) Against problem size, per input, with the points moving 0.1 Δ per step. (b) At 128³ against how far the points move per step; the grey band is the exact start, the cost of building again instead. The cost that grows with the displacement is the flipping and reconnecting of the mesh; the check, the geometry and the per-cell results stay about the same (jittered: 6.6 ns per cell at 0.03 Δ, 17.9 ns at 0.3 Δ).

![Speed of the mesh update](paper/figures/fig11_mesh_update.png?v=1126c)

**Fig. 12: The mesh update over a long run, and against other codes.** (a) Over 500 steps at 0.1 Δ, jittered, with and without a re-sort of the mesh in memory every 50 steps; the legend gives the rate over the whole run, re-sorts included. The re-sort restores memory order as the moving points scramble it, costs 2.0–2.3 ns per cell and allocates nothing; it is on by default, every 25 updates. (b) Against the mesh update of the other codes that have one, jittered input at 128³.

![The mesh update over a long run and against other codes](paper/figures/fig12_mesh_update_run.png?v=1126c)

### A moving-mesh code on the library

Figs. 1–12 are made with this library alone. **Figs. 13–15 need [luna-cpp](https://github.com/Ulli1991/luna-cpp)**, the finite-volume hydrodynamics code built on it: their runs are luna-cpp's test programs (`hydro_1d` for Fig. 13, `hydro_kh2d` for Fig. 14, `hydro_wave3d vortex` for Fig. 15), and this repository holds only their output (`paper/data/luna/`) and the scripts that draw it. The reference curves of other codes in those figures (LUNA, AthenaK) come from those codes' own runs.

**Fig. 13: Titarev–Toro shock–entropy interaction.** luna-cpp on the 1D moving mesh at 8192 cells against LUNA's Cartesian MUSCL scheme, the static mesh, a high-resolution LUNA run and AthenaK (PPMX): the whole tube, and zooms behind the shock, on the entropy waves, on the waves near the shock and on the shock (figure of luna-cpp, `docs/figures/titarev_toro.png`).

![Titarev-Toro on the moving mesh](paper/figures/fig13_titarev_toro.png?v=1126b)

**Fig. 14: Kelvin–Helmholtz instability.** The smooth shear layer of McNally, Lyra & Passy (2012) with luna-cpp on one MI300A. (a) The density at t = 2 on the moving mesh at 1024² cells. (b) The amplitude of the seeded velocity mode against time at 1024² for Kikkou + luna-cpp on the moving mesh and on a static mesh (Kikkou builds it once from the initial points), LUNA on a fixed Cartesian grid, AthenaK, and Arepo at 256² (the curves lie on one another), with the slope of linear theory for this setup, σ = 2.83 (the linearised compressible Euler equations about the same density and velocity profiles). The growth rates measured between t = 0.6 and 1.2 at 256², 512² and 1024² are 2.81, 2.84, 2.85 on the moving mesh, 2.84, 2.85, 2.85 on the static mesh, 2.80, 2.83, 2.84 for LUNA 2.84, 2.85, 2.85 for AthenaK and 2.82 for Arepo at 256², within 1.3 % of theory; Arepo at 512² and 1024² is running.

![Kelvin-Helmholtz instability on the moving mesh](paper/figures/fig14_luna_kh.png?v=1127c)

**Fig. 15: 3D isentropic vortex.** The Yee vortex in 3D with luna-cpp. (a) The density in the plane through the vortex on the moving mesh at 256³ cells after 10 time units (Kikkou + luna-cpp on one MI300A). (b) The L1 error of the density against resolution for Kikkou + luna-cpp on the moving mesh and on a static mesh (Kikkou builds it once from the initial points) and LUNA on a fixed grid (runs of an earlier library version), with second order for comparison.

![3D vortex convergence of luna-cpp](paper/figures/fig15_luna_vortex.png?v=1127b)

The figures are numbered in the paper's order; a letter marks the parts of one figure. Each is drawn by one script in [`paper/scripts`](paper/scripts) from the data in [`paper/data`](paper/data); the PDFs are next to the PNGs in [`paper/figures`](paper/figures).

## How it works

Fig. 1 above shows the build in one 2D example and Fig. 10 the mesh update; Figs. 2 to 4 show the three central ideas of the build in detail: the integer grid with its Morton cell list, the clipping of a cell, and the exact decisions.

Each stage is explained, with figures, in [docs/how_it_works.md](docs/how_it_works.md): the whole method panel by panel, the control flow of `update()`, one step and a rebuild in detail, where the data lives, how the GPU touches memory, and the memory pools and limits.

### The stages, in the order a call runs them

1. **Quantisation and exact predicates** (`exact_predicates.hpp`, `Mesh::snap`). Positions are quantised to integer coordinates on a 2³⁰ grid across the box, where every geometric test can be done exactly. Ties are broken by particle id.
2. **The cell list** (`neighbor_search.hpp`). Particles are sorted along a Morton curve, and each gets a grid level fitted to the local density.
3. **Clipping** (`shell_grid.hpp`, `shell_cell.hpp`, `shell_voronoi.hpp`, `shell_voronoi_warp.hpp`, `shell_limits.hpp`). Each cell is cut from a large cube by its neighbours' bisectors, nearest first, until no particle within twice its radius is left. Its face rings are written in a canonical form (faces by neighbour id, each ring from its least id), so the mesh's numbering does not depend on how a cut keeps its vertices.
4. **The exact start** (`tet_start.hpp`). The clipped face rings become tetrahedra, which are checked exactly; the cells around any error are clipped again exactly.
5. **The persistent tetrahedra** (`tet_mesh.hpp`). Vertices, adjacency, circumcentres and face rings are kept from step to step.
6. **The repair** (`tet_repair.hpp`). Each step screens for tetrahedra that may fail, then flips them in rounds on the device; votes settle conflicting flips.
7. **The fallbacks** (`tet_local.hpp`, `tet_flips.hpp`, `voronoi_mesh.hpp`). Stuck regions are clipped again on the device and stitched in, or the whole mesh is rebuilt (the host finish is opt-in); a mesh whose volumes do not fill the box is rebuilt too.
8. **Geometry** (`tet_mesh.hpp`). Circumcentres, then face areas and centroids, then cell volumes.
9. **`update_cells()`** (`tet_cells.hpp`). Per-cell face lists, with volumes and centroids summed in a fixed order.
10. **Memory order** (`mesh_order.hpp`, optional, `Layout`). Between the repair and the geometry: cells re-sorted along a curve, tetrahedra and faces after them; faces numbered by owner; an owner bit in list entries.

2D (`voronoi_mesh_2d.hpp`, `polygon_clip.hpp`, `tri_mesh.hpp`, `tri_repair.hpp`, `tri_finish.hpp`) runs the same stages on triangles, with exact clipping. 1D (`sorted_mesh.hpp`) quantises the generators to a 2⁵² grid, sorts them and supports `insert()` and `remove()`.

The cell list and the repair by flips have their own figures in [docs/how_it_works.md](docs/how_it_works.md).

## What it computes

Every path takes positions in a periodic box, quantises them to integer coordinates on a 2³⁰ grid (across the longest side) and decides topology with exact predicates. Rates are on one A100 at 1305 MHz, double, jittered input ([measurements](docs/measurements.md#rebuild-start-and-step-rates)); B/cell is the peak GPU memory per cell.

| Path (API) | Returns | Exact topology | M cells/s; B/cell | For |
|---|---|---|---|---|
| Full rebuild: `voronoi::Mesh<3>::rebuild(x)`, or the first `update(x)` | per cell `volume()`, `centroid()` (after `update_cells()`), face list `cell_face_start()` / `cell_face()`; per face `owner()`, `neighbour()`, `area()` (vector), `face_centroid()`; the Delaunay tetrahedra (`tetrahedra()`, an internal accessor) | yes: clipping, then an exact check of every tetrahedron, exact rebuild where it fails | 24.9 (128³, the exact start: clipping with rings + tetrahedra); 1951 | a Voronoi or Delaunay mesh of a point set: mesh generation, neighbour graphs, geometry |
| Clipping rebuild alone: `shell_voronoi::construct_warp` into `shell_voronoi::Cells` | per cell status, volume, centroid, face count; per owned face neighbour, area vector, centroid | certified cells (no particle within twice the cell's radius left uncut), rounded cuts; a cell whose faces do not close is built again exactly ([#64](https://github.com/Ulli1991/voronoi-cpp/issues/64)), otherwise no exact check of the topology afterwards ([#30](https://github.com/Ulli1991/voronoi-cpp/issues/30)) | 40.4 (128³); 701 | cells of a static point set when faces are wanted and no persistent mesh |
| Moving step: `Mesh<3>::update(x)` + `update_cells()` | the same as the full rebuild, repaired by exact flips; face numbers kept where no flip touched them; particles renumbered along a Hilbert curve every 25 updates (`permutation()`; `Layout::every = 0` keeps them) | yes | 211 at 0.03 mean spacings per step (128³); 1911 (128³, re-sorts included) | moving meshes: particles that move a little each step (moving-mesh hydro such as [luna-cpp](https://github.com/Ulli1991/luna-cpp), Lagrangian particle methods) |
| Volumes only: `shell_voronoi::volumes_and_centroids(exec, box, x, volume, centroid)` | per cell volume and centroid, bit-identical to the clipping rebuild's | certified cells, as the clipping rebuild | 41.0 (128³, device to device, cell list included); 101 | density estimates (1 / volume), Lloyd relaxation and centroidal Voronoi tessellations, molecular-dynamics and point-cloud analysis |
| 2D: `voronoi::Mesh<2>` | the same as `Mesh<3>` on triangles (edges as faces, areas as volumes) | yes | build 100, step 765 (2²⁰ cells, 0.03 spacings); 537–574 | 2D meshes and particle sets |
| Geometry derivatives: `voronoi::GeometryDerivative<Mesh>` (`geometry_derivative.hpp`), 2D and 3D | how V, c (per cell) and A, x_f (per face) change with the generator positions at the current topology: `tangent(dx, dV, dc, dA, dxf)` and its transpose `adjoint(Vbar, cbar, Abar, xfbar, xbar)` | the mesh's (the derivative holds the topology fixed) | 3D 128³: tangent 163, adjoint 39.7; 2D 2²⁰: 1239, 429 ([measurements](docs/measurements.md#geometry-derivatives-63)); scratch 408 (3D adjoint; 199 for the tangent), 68 (2D) on top of the mesh | shape and mesh optimisation (centroidal tessellations, energies of V and A), sensitivities and inverse problems on moving meshes |
| 1D: `voronoi::Mesh<1>` | sorted cells: lengths, centroids, the two faces per cell | yes | 18,905 per moving step (2²⁰ cells, 1095 MHz, older code) | 1D tests and particle methods; periodic ends or walls (`voronoi::Ends`) |

Faces cost most of the memory: a 3D cell has about 16 faces (15.9 measured; each stored once, 8 per cell), so when faces are not needed, `volumes_and_centroids` takes 101 B/cell against 671 for the clipping rebuild with faces, both measured with the cell list in the library benchmark.

Not available yet: weighted (power, Laguerre) diagrams; non-periodic boxes in 2D and 3D (only periodic; 1D has walls); face velocities (the caller computes them from the motion); cells larger than the certification rule allows (about 6 or more particles across the shortest side, see [usage.md](docs/usage.md#what-a-caller-can-rely-on)). The fast warp kernel runs on CUDA and on HIP (one 64-lane wavefront per cell); other backends (OpenMP, Serial) run the per-thread kernel, the same cells.

## Install and build

Dependencies: CMake 3.16 or later and a C++17 compiler (gcc 14/15 tested); Kokkos 5.0 (5.0.2 in CI, 5.0.99 on Raven) with CUDA, OpenMP or Serial. CUDA uses `Kokkos_ARCH_AMPERE80` on an A100, Kokkos' `nvcc_wrapper`, CUDA 13.0 and `Kokkos_ENABLE_CUDA_LAMBDA` (the default in 5.x). Nothing else: the library is header-only (`src/neighbour_search/`, `src/voronoi_construct/`) and CMake exports it as `voronoi_library`.

CUDA (A100), on Raven:

```sh
module load gcc/14 cuda/13.0 cmake
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
  -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper
cmake --build build-cuda -j4
```

OpenMP (CPU), on Raven:

```sh
module load gcc/15 cmake
cmake -S . -B build-omp -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/u/uli/kokkos-gcc15 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-omp -j4
```

Elsewhere, point `CMAKE_PREFIX_PATH` at a Kokkos installation with the backend you want. The compiler flags in use, sanitizer and lint builds, the repository layout and CI are in [docs/usage.md](docs/usage.md).

## Using it: `voronoi::Mesh`

```cpp
#include "voronoi_mesh.hpp"

voronoi::Mesh<3> mesh(Kokkos::DefaultExecutionSpace{}, box);   // a cube of side box, or
// voronoi::Mesh<3> mesh(exec, exact_predicates::Box(lx, ly, lz)); // any three sides
mesh.update(x);          // x(i, a): positions in [0, side a), particle i = index i
// ... move the particles ...
voronoi::Report r = mesh.update(x);   // repairs the mesh; exact on return
mesh.update_cells();     // per-cell face lists, ordered volumes and centroids
// Faces f < mesh.faces(): owner()(f) < neighbour()(f), area()(f, a) from
// owner to neighbour, face_centroid()(f, a) relative to the owner.
// Cells i: volume()(i), centroid()(i, a) relative to the generator, faces
// cell_face()(k) for k in [cell_face_start()(i), cell_face_start()(i + 1)).
```

- Particles are the caller's indices; ties between cospherical particles are broken by index, so a permuted input gives the permuted mesh.
- Each face is stored once, by the lower id, so a flux applied with opposite signs conserves exactly; `update_cells()` sums in a fixed order and gives the same bits every run. The rebuild (clipping) gives the same bits every run too, also on degenerate input such as lattices and cospherical shells ([#72](https://github.com/Ulli1991/voronoi-cpp/issues/72)).
- Every cell must be certified within one periodic image: in practice about 6 or more particles across the shortest side; otherwise `update()` throws, stating the rule.
- With MPI (`-DVORONOI_MPI=ON`): `voronoi::DistributedMesh` (`distributed_mesh.hpp`), one `Mesh<3>` per rank over its own particles and a layer of ghosts, with `redistribute`, `exchange` and `accumulate` for the caller's arrays ([docs/distributed.md](docs/distributed.md)).
- Options: `clip(x, cells)` for a local rebuild, `volumes_and_centroids` without a mesh, `set_layout(voronoi::Layout)` to keep memory order on long runs, `for_each_face` and `faces_on_read` to skip stored face rows, `same_bits_as_host` for the host's bits on a GPU; `voronoi::Engine` (`voronoi_engine.hpp`) picks cpu, gpu or hybrid at run time in a build with both backends.

Geometry derivatives (2D and 3D, `#include "geometry_derivative.hpp"`):

```cpp
voronoi::GeometryDerivative<voronoi::Mesh<3>> d(mesh);  // after update() and update_cells()
d.tangent(dx, dV, dc, dA, dxf);              // position changes dx -> changes of V, c, A, x_f
d.adjoint(Vbar, cbar, Abar, xfbar, xbar);    // adds the transpose to xbar (an empty bar counts as zero)
```

- The 3D adjoint keeps 408 B/cell of scratch at 128³ by default; `d.set_wide_adjoint_scratch(true)` trades 1036 B/cell for 1.23x on an A100 (40.5 -> 49.8 M cells/s, job 33601864) and 2.3 to 2.7x on 72 CPU cores (4.2 -> 9.7 to 11.5 M cells/s, job 33602461), commit 051f27b ([usage](docs/usage.md#geometry-derivatives)).
- They differentiate the formulas the mesh evaluates, with the offsets between quantised positions taken as continuous; the topology is held fixed, so across a flip the derivative is one-sided (the geometry itself is continuous there).
- The adjoint gathers per vertex and per cell in a fixed order, with no atomics: the same bits every run. Details and costs: [docs/usage.md](docs/usage.md#geometry-derivatives).

Everything a caller can rely on, and the options of the benchmark driver `voronoi_bench`, is in [docs/usage.md](docs/usage.md#what-a-caller-can-rely-on).

## Measured performance

One A100 40 GB, double precision, periodic unit box, M cells/s (million cells built or updated per second of GPU time); jittered input unless stated.

| M cells/s | 128³ | 256³ |
|---|---|---|
| Full rebuild (warp clipping), jittered / white noise / halo (jobs 33206253, 33232736) | 40.4 / 20.3 / 15.8 | 40.6 / 20.4 / 17.1 |
| Exact start (clipping with rings + Delaunay check; jobs 33232737, 33238615) | 24.9 | 21.5 |
| Volumes and centroids only (device to device; job 33239058) | 41.0 | 42.3 |
| Moving step + `update_cells()`, 0.03 / 0.1 / 0.3 spacings per step, steps 2 to 10 (job 33170735, 1305 MHz) | 211 / 135 / 77.0 | 269 / 194 / 111 |
| The same over 500 steps of a smooth flow (re-sort every 25 updates, its cost included) | 230 / 170 / 101 | – / 229 / – |

Peak GPU memory: 701 B/cell for a plain rebuild, 1911 B/cell for a moving step with face lists, re-sorts included (128³).

- All rates, every input, long runs, GPU against a CPU node, and 2D and 1D: [docs/measurements.md](docs/measurements.md).
- Against the other public Voronoi and Delaunay libraries, with the full table and what cannot be matched: [docs/library_benchmark.md](docs/library_benchmark.md#the-full-table).
- Every change tried, with its measured effect and why it was kept or dropped: [docs/tried.md](docs/tried.md).

## Tests

Fourteen CTest programs (23 tests) specify the library against exact references that share no code with it: predicates, clipping, the start, the repair after every step, the `voronoi::Mesh` contract, special cases, distortion flows, 2D and 1D, fuzzing and metamorphic tests, and the geometry derivatives against central differences. What each specifies, run times and what PASS means are in [TESTING.md](TESTING.md).

```sh
ctest --test-dir build-cuda --output-on-failure         # A100: ~5 minutes
OMP_NUM_THREADS=1 ctest --test-dir build-omp            # one CPU core
```

## Limitations and open items

- Periodic boxes only in 2D and 3D (1D has walls); box sides from 1e-75 to 3e77; particles on one grid position are refused by name.
- Two fuzz cases are not yet explained ([#45](https://github.com/Ulli1991/voronoi-cpp/issues/45)); builds where most cells are large, such as points on surfaces, are slow ([#49](https://github.com/Ulli1991/voronoi-cpp/issues/49), [#60](https://github.com/Ulli1991/voronoi-cpp/issues/60)).
- Memory limits 3D on one A100 to about 256³ today ([#28](https://github.com/Ulli1991/voronoi-cpp/issues/28)); refinement and derefinement are not implemented yet.
- Many ranks (MPI, one GPU or one group of cores each): `voronoi::DistributedMesh` builds and moves the 3D mesh across ranks, exact for every owned cell; tested on CPU ranks only so far, not yet on GPUs or measured for scaling ([docs/distributed.md](docs/distributed.md)).

Every limit and open bug: [docs/limitations.md](docs/limitations.md) and the [issues](https://github.com/Ulli1991/voronoi-cpp/issues).

## Roadmap

Next: bound the time of builds with large cells ([#49](https://github.com/Ulli1991/voronoi-cpp/issues/49)), cut memory to 384³ on one A100 ([#28](https://github.com/Ulli1991/voronoi-cpp/issues/28)), point insertion and removal in 2D and 3D ([#25](https://github.com/Ulli1991/voronoi-cpp/issues/25)), multi-GPU, and refinement in 3D. What is done and the full list: [docs/limitations.md](docs/limitations.md#roadmap).
