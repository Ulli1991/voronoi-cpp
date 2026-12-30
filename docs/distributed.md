# The mesh on many ranks (MPI)

`voronoi::DistributedMeshN<D, Exec>` (`src/distributed/distributed_mesh.hpp`, CMake option `VORONOI_MPI`; aliases
`DistributedMesh<Exec>` for 3D and `DistributedMesh2D<Exec>` for 2D) is the 2D or 3D mesh spread over the ranks of an
MPI communicator: one `voronoi::Mesh<D>` per rank, on any Kokkos backend, exact for every cell the rank owns. This note
gives the method, why it is exact, what it costs, what is tested, the hardware it is designed for, and what is still
open. Status 2026-12-30: built and tested on CPU ranks (OpenMP/Serial, Open MPI 4.1.6 on x86-64 Linux and Open MPI
5.0.11 / Kokkos 5.3.0 / Clang 21 on macOS Apple Silicon, 1 to 8 ranks); nothing here has run on a GPU or on more than
one node yet.

## Using it

```cpp
#include "distributed_mesh.hpp"

voronoi::DistributedMesh<> mesh(MPI_COMM_WORLD, exec, box);  // the global periodic box
auto report = mesh.update(x);        // x(i, a): this rank's particles in the global box; collective
if (report.redistributed) {          // the particles this rank owns changed (always on the first update)
    mesh.redistribute(x);            // rows follow their particles, across ranks
    mesh.redistribute(u);            // ... every per-particle array of the caller
}
mesh.exchange(u_local);              // rows owned() .. size() - 1 (ghosts) from the ranks that own them
auto& local = mesh.mesh();           // Mesh<3> over size() particles: owned first, then ghosts
// faces f of `local` with owner(f) < mesh.owned() or neighbour(f) < mesh.owned() are exact; cells i < mesh.owned() too
mesh.accumulate(du_local);           // the reverse: ghost rows added to their owners' rows
```

- The first `update` takes any split of the particles over the ranks, cuts the domains, moves every particle to the
  rank of its brick and orders each rank's particles along a Hilbert curve.
- Later updates fetch the ghosts' positions and repair each rank's mesh by flips (`Mesh::update`). Only when some owned
  cell is no longer covered by its rank's ghosts does every rank migrate, import ghosts anew and build from scratch
  (`report.imported`).
- `grid_steps()` are all `size()` particles on the global grid (steps of `sides().step`), exact; a caller that moves
  particles by whole steps adds to these modulo `sides().period`.
- `mesh().positions()` are in the rank's own box: add `origin(a)` and wrap into the global box. Area vectors and face
  centroids (relative to the owner) need no shift.
- Ghost cells (i >= `owned()`) and faces between two ghosts are not the global mesh's and must not be used.

## Method

1. **Domains** (`domain_tree.hpp`). The box is cut into one brick per rank by recursive bisection (a k-d tree over the
   ranks, any number of them): a node is cut across its longest side where the left part holds its share of the
   particles. The cut is a coordinate on the 2³⁰ integer grid of the exact predicates, so a particle's rank is decided
   by integers. The cut is found by counting particles in 64 bins of a bracket that narrows 64-fold a round: 5 rounds a
   level, log₂(ranks) levels, each round one kernel over the rank's particles and one `MPI_Allreduce`; all nodes of a
   level are cut at once and nothing is gathered on one rank. The domains are cut again when the fullest rank holds
   more than `imbalance` (1.2) times the mean.
2. **Ghosts.** A rank's box is its brick widened by a layer on every side (the whole axis where that reaches around
   the global box). It asks the ranks whose bricks meet that box (found in its copy of the tree) for their particles
   inside it; they answer and remember what they sent, so later steps resend the same particles without asking.
   Requests go by `sparse_exchange` (the NBX algorithm: synchronous sends, probes, a non-blocking barrier), so a rank
   talks only to the ranks it overlaps.
3. **The rank's mesh.** The box is closed into a torus of its own, on the global grid: `Box::on_grid` gives a periodic
   box with the same step and fewer steps per side, and a particle's local integer coordinates are its global ones
   minus the box's corner. The rank builds an ordinary `Mesh<3>` there. Far from the seam it is the global mesh; at the
   seam the outermost ghosts meet ghosts from the opposite side, which makes cells that mean nothing but keeps every
   cell small and the mesh a valid one (certified cells, Euler count, volumes filling the rank's box).
4. **Which cells are right.** A tetrahedron of the rank's mesh is one of the global mesh if its circumsphere lies inside
   the part of the rank's box from which the rank holds every particle (next section). `slack()` is the least distance,
   over the tetrahedra with an owned corner, from the circumsphere to the faces of the box; the mesh is used while it
   exceeds the drift since the import. Right after an import a rank whose slack is below half the skin widens its own
   layer and imports again (other ranks only answer), so a rank in a void gets a thick layer and a rank in a clump a
   thin one.
5. **Moving.** Every update adds the largest coordinate change of any particle on any rank to the drift (one
   `MPI_Allreduce`). A ghost that leaves its rank's box re-enters at the opposite face, inside the strip the drift
   already distrusts. A second `MPI_Allreduce` agrees on whether any rank is out of slack; then all ranks migrate
   (particles to the rank of their brick, again by `sparse_exchange`), import and build.

## Why owned cells are exact

Let E be a rank's box in the global box, D the drift since the import, and C the box E shrunk by D on every side that
is not a side of the global box.

- At the import the rank holds every particle inside E. A particle it does not hold was outside E and has moved by at
  most D along each axis, so it is outside C. A ghost that left E was put back within D of the opposite face, so its
  copy is outside C too. Hence the rank's particles inside C are exactly the global particles inside C, at the same
  integer coordinates up to one shift.
- The rank's mesh is the Delaunay tetrahedralisation of its particles on its torus, ties broken by the symbolic
  perturbation. A tetrahedron whose circumsphere lies inside C has a sphere empty of the rank's particles, hence of all
  particles, and distances inside C are the same on the rank's torus and in the global box: it is a tetrahedron of the
  global mesh.
- If every tetrahedron around an owned particle is such a tetrahedron, they close around it, so they are all the
  tetrahedra of the global mesh around it, and its Voronoi cell (their circumcentres) is the global one.

`slack()` tests the first condition per tetrahedron in double precision with 2 grid steps of margin; the centre and
the radius are each good to well under a step.

Ties. Exactly cospherical particles are triangulated by particle index, and a rank's indices are its own, so two ranks
can pick different tetrahedra inside a cospherical set. The cells are the same; faces of zero area can differ. The
lattice test compares faces above 10⁻⁹ spacings² for this reason.

Bits. Two ranks compute the geometry of a face between their particles in different frames and orientations, so the
two results agree to rounding, not bit for bit. A solver that needs exact conservation across ranks computes each such
face on one rank and returns the other side with `accumulate`.

## Cost and scaling

Per step each rank does its own `Mesh::update` over owned + ghost particles, one message to and from each neighbouring
rank (12 bytes per ghost) and two `MPI_Allreduce` of one number. No per-step work or memory grows with the number of
ranks except the copy of the tree (4 integers per rank) that every rank keeps. An import adds the requests, the
migration and a build from scratch; cutting the domains adds 5 log₂(ranks) reductions of 64 counts per open node (the
deepest level sums 64 × ranks / 2 counts in one reduction, the term to watch past 10⁵ ranks).

The ghost layer is `halo` (3 mean spacings, then whatever the rank's cells need) plus `skin` (1 spacing). Its share
falls with the rank's size: a layer of 4 spacings around 32³ owned cells is 95 % more cells, around 256³ it is 10 %.
So GPU ranks, with 10⁷ cells each, carry few ghosts, and CPU ranks should not be made too small; one rank per NUMA
domain or socket with OpenMP threads inside is the layout to start from. A thicker skin means more ghosts and fewer
imports; the test flow at 0.1 spacings a step imports every 8 to 10 steps with skin 1.

Measured rates: none worth stating yet. The only machine so far is a 4-core VM shared with other jobs
(`distributed_bench` prints build and step rates, the share of each phase, and ghosts per owned cell).

## Hardware

The layer is plain Kokkos and MPI, so it follows the mesh to every backend the mesh runs on. One rank drives one
device (`exec`), or one group of cores.

| Machine | Backend | Ranks | MPI buffers |
|---|---|---|---|
| A100, H100, H200 nodes (x86 host, discrete GPUs) | CUDA | one per GPU | `gpu_aware_mpi` where the MPI is built for CUDA (Open MPI + UCX, Cray MPICH, MVAPICH); otherwise staged through host memory |
| GH200 (Grace Hopper: Arm host, H100-class GPU, NVLink-C2C) | CUDA | one per GPU | as above; staging is cheap, host and device share fast links |
| MI250X (Frontier/LUMI class: two GPUs a card) | HIP | one per GPU (two a card) | `gpu_aware_mpi` with Cray MPICH's GTL |
| MI300A (APU: CPU and GPU share one memory) | HIP | one per APU | either: there is no host/device copy to save |
| MI300X, MI355X | HIP | one per GPU | `gpu_aware_mpi` where available |
| CPU nodes (x86, Grace, EPYC) | OpenMP or Serial | one per NUMA domain or socket, threads inside; or one per core with Serial | host memory, no staging |

What differs between them, and where it lives in the code:

- **Kernels.** The clipping's warp kernel runs on CUDA and HIP, the per-thread kernel elsewhere (README). The layer's
  own kernels (snap, pack, unpack, selection, histogram, slack) are simple range loops on `exec`.
- **Buffers.** `stage()` hands MPI the device buffer when `gpu_aware_mpi` is set or the memory is host memory, and a
  reused persistent host copy otherwise; send/receive scratch views are also kept across calls (grown on demand).
  Pinned host buffers and persistent requests are not used yet.
- **Memory per rank.** A moving mesh takes about 2000 B/cell, so 256³ cells fit an A100 40 GB; an H100 (80 GB), H200
  (141 GB), MI300X (192 GB) or MI355X (288 GB) holds about 2, 3.5, 5 and 7 times that. Ghosts take the same bytes as
  owned cells.
- **Several GPUs per node.** Each rank must be given its own device (`--kokkos-device-id`, or the launcher's binding);
  the layer does not choose.
- **Bits.** CUDA, HIP and the host round differently unless `Layout::same_bits_as_host` is set; topology is the same.
  Mixed machines (CPU ranks next to GPU ranks) therefore agree in topology and to rounding in geometry.

## Tests

`distributed_test` (CTest `distributed.1`, `.2`, `.3`, `.5`, `.8`: the rank counts) compares every owned cell with one
`Mesh<3>` of all particles, built on every rank: neighbours across faces of nonzero area, face area vectors, volumes,
the owned volumes filling the box, ghost positions equal to their owners', and `accumulate` returning one row per
ghost. Particles are dealt to the ranks by id, so the first update migrates nearly all of them. Cases: uniform random
(12,000), clustered (16,000, clumps over a background), a 1 × 2 × 0.5 box, a 20³ lattice, 30 steps of a smooth flow at
0.1 spacings (checked every step; 4 imports), 20 steps of the same on the clustered input, and a first guess of the
ghost layer far too thin (0.5 + 0.25 spacings), which must grow, and 5 steps with `always_import` (an import at every
update, the option callers use to test what they do at an import).

## Limits and open items

- 2D and 3D (`DistributedMesh2D` and `DistributedMesh`); `Mesh<1>` has no distributed form (1D stays single-rank by
  design). Periodic global box only, as the mesh.
- An import rebuilds every rank's mesh from scratch and allocates a new `Mesh<3>` (its box changed), so views of the
  rank's mesh do not survive it. Ghost insertion and removal in the persistent mesh (#25) would remove both.
- The drift is one number for all ranks: one fast particle anywhere triggers the import everywhere.
- Ties and bits across ranks: see above.
- The domains are balanced by particle count only (no weights), and a cut is never moved a little: it is all or
  nothing.
- A rank's message is limited to 2³¹ bytes (one MPI count).
- Not done: persistent and pinned buffers, overlap of communication with the interior's work, face-neighbour-only
  ghost lists for a solver, checkpointing.
