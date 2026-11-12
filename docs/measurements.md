# Measurements: provenance

Where each number in the [README](../README.md) comes from: jobs, commits, clocks and the setup details left out of the README. Sections follow the README headings.

## Measured performance

One A100 40 GB (Raven gpu1), double precision, periodic unit box. Rates are million cells per second, cells processed per second of GPU time.

| Rows in the README table | Job | Commit |
|---|---|---|
| Moving-mesh update, `update_cells()`, update plus `update_cells()`, 128³ and 256³ | 32231679, 32231432 (interleaved with main 5d23b26; [step kernels](#step-kernels-at-todays-bytes-2026-11-12)) | `step-kernels` |
| Full rebuilds at 2.1M | 31952136 (interleaved runs of main and this tree) | main 16e7769 |
| Exact start, the sum row, at 2.1M | 31701509 | 2311937 |
| The 256³ column, except the moving-mesh rows | 31694457 | f32c909 (older than the current code, which is faster there) |
| Moving-mesh rows (also in research_notes/mesh_speed_2026-11-04.md) | 31886231, 31886232 | |

Moving-mesh update rates are per step of a smooth flow that moves the points by the given number of mean interparticle spacings, spacing = (box volume / n)^(1/3). Steps are medians of steps 2 to 10 on jittered points. At 256³ the step moves particles by the same number of spacings, but the flow varies on the box scale, so neighbours shear half as much per step (half the flips per cell).

On jittered, uniform and clustered input at 0.1 and 0.3 spacings no triangle ever sticks. The first step out of a degenerate start (wave lattice, 2.1M) is repaired on the device alone in 0.81 s (job 31701509, research_notes/shrink_2026-10-31.md). Icosahedral shells at 1e-9 still leave about 8k of 262k stuck (host or rebuild).

Device memory: plain warp rebuild 701 B/cell (656 at 256³). Peak during start and steps, with face lists, 2028 B/cell (2007 at 256³, 34.8 GB in use), older code; the current step peak is 1998 B/cell at 128³ and 256³ alike, 1950 for the mesh's arrays (job 32145254, [measure_2026-11-10.md](measure_2026-11-10.md)). The per-cell face lists account for most of the step peak above the 2080 B/cell of commit 2fd8b50 (about 140 B/cell; not measured separately).

### Inputs

All in the periodic unit box, generated in `src/test/support.hpp`.

| Name | Points | Tests |
|---|---|---|
| jittered | cubic lattice, each point moved randomly by up to ±0.1 lattice spacing per axis | the typical hydro start; nearly regular, about 16 faces per cell |
| uniform random | independent uniform points | unstructured cells of very different size and shape |
| clustered | 8 Gaussian blobs (σ = 0.04) with 80 % of the points, 20 % uniform background | density contrast about 1:500 (blob centre to void) |
| halo | 4 halos with ρ ∝ 1/(r² + c²) to r = 0.2, c = 0.002, 90 % of the points, 10 % background | density contrast about 1:10⁴ (core to edge) |
| lattice | perfect cubic lattice | fully degenerate: 8 points on every circumsphere |
| wave (moved lattice) | the lattice with every point moved by up to 1e-5 spacing | nearly degenerate: ties broken only by tiny offsets |

### Non-cubic box

Job 31702953 (research_notes/box3_2026-10-31.md). Kelvin-Helmholtz-like slab, Lx = Ly = 2, Lz = 16 spacings: `--box=2,2,0.0625` with 512 x 512 x 16 = 4.2M cells, and `--box=2,2,0.03125` with 1024 x 1024 x 16 = 16.8M cells.

| M cells/s | 4.2M | 16.8M |
|---|---|---|
| Warp rebuild, jittered | 39.9 | 39.9 |
| Warp rebuild, uniform | 19.9 | 20.0 |
| Exact start | 11.6 | 12.0 |
| Steps at 0.03 spacings | 105 | 108 |

The bench flow, stretched with the box, shears across the 16-cell thickness: 4x the flips per cell of the cube. Peak 2192 B/cell at 16.8M. The cubic case is bit-identical to the cubic-only code and within 0.3 to 0.7 % of its rebuild speed.

### Long runs

Job 31953232 (128³, 0.1 spacings per step): the step falls from 118 M cells/s at step 100 to 59 at step 500. Issue: https://github.com/Ulli1991/voronoi-cpp/issues/34. On Sedov the loss is at most 4.5 % over a run.

### GPU against a full CPU node, same code

Commit 57201bc built with the Kokkos OpenMP backend on one Raven CPU node (2x Xeon Platinum 8360Y, 72 cores, `OMP_PROC_BIND=spread`, job 31796079), against one A100 40 GB (jobs 31795767, 31795035). 2,097,152 cells, double.

Hardware ratios A100 / node: about 3.9 in memory bandwidth (1.55 TB/s against about 0.4 TB/s) and 1.8 in FP64 peak. Every phase gains more than the bandwidth ratio. The clipping is latency- and divergence-bound (DRAM traffic under 1 % on the GPU), the flip repair is many small parallel rounds with atomics, and even the bandwidth-like hydro passes gain 1.6 to 3x beyond bandwidth. The CPU build is the generic Kokkos OpenMP path (per-thread clipping, no hand vectorisation), so a CPU-tuned code would narrow the gap.

### 2D and 1D

`voronoi::Mesh<2>`: job 31952137, one A100 at 1305 MHz, double, Morton order, 0.03 spacings per step. Jittered at 0.1 / 0.3 spacings: 770 / 744 at 2²⁰, 1024 / 1015 at 2²⁴. Peak device memory 537 to 574 B/cell (3D: 1998 to 2028 B/cell at 2.1M, job 31952136). Details: research_notes/mesh_2d_2026-11-05.md.

`voronoi::Mesh<1>`: job 31888427, mesh phases of a moving Sod run at 1095 MHz (older than this branch, research_notes/stage1_1d_2026-11-04.md).

### After the fixes of #29, #30, #35, #36 (2026-11-09)

128³ rows of the README, one A100 at 1305 MHz, origin/main 11745ea against the fix branch in the same jobs: rebuilds job 32094782, moving steps job 32094783 (median of steps 2 to 9). Steps 0.03 / 0.1 / 0.3: 204-208 / 117-118 / 57.0 before, 198-200 / 115-116 / 56.5 after. Rebuilds unchanged at 39.4 / 19.7 / 15.4. Geometry checksums identical in the unit cube at 0.03 and 0.3, different in a cube of side 0.05 (job 32095015).

256³ column: job 32093328 at 1095 MHz, voronoi-cpp 2190882 (before the fixes); steps include `update_cells()`.

### After the fix of #45 (2026-11-10)

128³, one A100 at 1305 MHz, origin/main 61e9914 against branch `fuzz-45` in the same job 32146167 (median of steps 2 to 9, two rounds each). Steps 0.03 / 0.1 / 0.3: 198.4 / 115.5 / 56.2 before, 195.5 / 113.5 / 55.7 after (1.5 / 1.7 / 0.9 % slower); `tet_mesh::faces` unchanged at 2.60 ms, `tet_repair::screen` 2.11 to 2.28 ms. Rebuilds unchanged (38.65 / 19.15 jittered / uniform). Geometry checksums differ in the unit cube and in a cube of side 0.05: centres stored from a corner in another periodic image now round at their wrapped position. A first version with a division per face vertex cost 4 to 10 % (jobs 32145669, 32145809).

### Mesh fuzz campaign (2026-11-06)

Driver `src/test/mesh_fuzz_test.cpp`, campaigns `scripts/mesh_fuzz_cpu.sh` and `scripts/mesh_fuzz_gpudev.sh` (the A100 campaign at millions of points is below), results in `build-fuzz/` on Raven: 3D on the CPU 115,598 cases (`camp2`, `camp3`), 1D 1,978,498, 2D 31,389, with sanitizers and bounds checks 731 (`asan_out`), on the A100 316 (`cuda_out`), none of them with millions of points. The 423 unexplained 3D failures rerun after the fix of #29 left 24 (#45).

### A100 mesh fuzz at 3e4 to 1.6e7 particles (2026-11-10)

`scripts/mesh_fuzz_a100.sh`, branch `fuzz-45` (the #45 fix), jobs 32145583, 32146360 and 32146363 (11 node-jobs of 15 minutes, four A100 each); results in `build-cuda/a100/results/` of the `voronoi-cpp-fuzz45` worktree on Raven, HANG rechecks in `build-cuda/a100/hang/`. The first jobs ran the fix with a division per face vertex, the rest the committed code (same values but for exact half-period ties). 604 cases: 273 exact, 239 refused (130 coincident, 94 reach, 15 box range), 2 rough, 2 valid (more than 16000 planes in one cell), 3 WRONG, 85 HANG.

| Particles | Cases | exact | refused | other |
|---|---:|---:|---:|---|
| 3e4 to 1e5 | 239 | 116 | 121 | 1 rough, 1 WRONG |
| 1e5 to 1e6 | 167 | 88 | 76 | 2 valid, 1 WRONG |
| 1e6 to 4e6 | 68 | 37 | 30 | 1 rough |
| 4e6 to 1.6e7 | 45 | 32 | 12 | 1 WRONG |
| out of time | 85 | | | |

Profiles large / huge / giant: 432 / 56 / 116 cases. Every box family (cube, pow2, 123, ratio, ratiolong, hcp, long, rod, slab, thin, extreme) and generator (lattices sc, bcc, fcc, hcp, diamond; uniform, Poisson disc, quasi; jitter; Gaussian, power-law, shell, Fibonacci, filament, sheet, spiral, cusp clouds; density steps, voids, points on box faces, near and doubled pairs, coplanar and cospherical sets) had at least 22 cases. The 3 WRONG are all #48 (seeds 3000000000159, 3000000000237, 7000000000041); with its fix (edges represented by their lowest tetrahedron) 3000000000159 and 7000000000041 are exact and 3000000000237 is refused for 66 coincident particles, as the input has them. The cases out of time are #49: four rerun alone were still in their first `update()` after 830 s; two rerun on 36 CPU threads refused for reach after 353 and 713 s. The generator `quasi` puts every point on one plane (1/g² + 1/g³ = 1 for the plastic number g), so its cases test only that.

### Per-vertex balls (P1) and directional boxes (R8) in the clipping (2026-11-12)

Branch `clip-bounds`; the bound with the measurement build (`-DVORONOI_MEASURE`, counters `rounds` to `clips_r8`), timings with the plain build, all on one A100 in jobs on `gpu1` and `gpudev`, 2,097,152 cells. Script `scripts/clip_bounds_a100.sh`; logs in `jobs/` of the `voronoi-cpp-clip` worktree on Raven.

**The bound** (job 32221981, the walk of main unchanged, the tests evaluated on the side). P1 for a grid cell: it meets the ball of a live vertex (with the margins of the skip); R8 for a grid cell: it meets the box around those balls. P1 for a clip: the particle lies in a vertex ball of the cell at its turn; R8 for a clip: the cell's bounding box does not rule it out. Rounds are the warp's particle rounds (one particle per lane each). Mean, p99 and max per cell:

| input | particles read: main, P1, R8 | rounds: main, P1, R8 | clips: main, P1, R8 |
|---|---|---|---|
| jittered | 76, 80, 80 / 32, 36, 47 / 32, 41, 63 | 3.0, 3, 3 / 1.04, 2, 3 / 1.06, 3, 3 | 21.9, 25, 28 / 16.0, 21, 26 / 21.7, 25, 26 |
| uniform | 103, 176, 344 / 57, 84, 121 / 76, 125, 206 | 15.1, 27, 49 / 9.8, 18, 30 / 12.2, 22, 37 | 48.0, 92, 188 / 17.9, 28, 45 / 39.1, 70, 121 |
| clustered | 112, 238, 1133 / 63, 141, 683 / 82, 167, 687 | 16.7, 38, 278 / 10.4, 20, 112 / 13.1, 27, 167 | 50.7, 106, 448 / 19.8, 34, 59 / 41.6, 75, 165 |
| halo | 115, 440, 3812 / 61, 130, 636 / 80, 180, 1184 | 18.0, 78, 535 / 10.5, 24, 138 / 13.4, 37, 259 | 53.6, 210, 2096 / 19.4, 34, 59 / 41.9, 88, 583 |

P1 leaves only the clips that cut (it is the clip's own test) and halves the particles read and the rounds on unstructured input, and cuts the tails most (halo p99 clips 210 to 34). R8 keeps 75 to 80 % of the rounds and 78 to 82 % of the clips there. P1 contains R8, so both together, or R8 cascaded before P1, leave what P1 leaves. On jittered input P1 and R8 remove two thirds of the reads and rounds; clips that cut nothing are 27 % there.

**Implementations, all slower** (median of 5 rebuilds, `construct_ms`, main and the variant in the same job, 1305 MHz on `gpu1` unless noted):

| variant | jittered | uniform | clustered | halo | lattice | wave |
|---|---|---|---|---|---|---|
| main 69de1d3, ms | 54.2 | 109.5 | 139.6 | 152.4 | 43.1 | 56.4 |
| P1 per candidate: each lane tests its buffered particle against every live vertex at the flush, then only new vertices after each cut (job 32222094, 1095 MHz) | +22 % | +15 % | +12 % | +10 % | +17 % | +18 % |
| P1 per grid cell, each lane against every live vertex, plus the above (job 32222186, 1095 MHz) | +64 % | +42 % | +41 % | +38 % | +36 % | +60 % |
| R8 box around the balls in double, per batch; grid cells and particles outside it skipped (jobs 32222688, 32222998, 32223108) | +18 to +24 % | +26 to +32 % | +26 to +34 % | +22 to +30 % | +14 to +22 % | +17 to +23 % |
| the same, grid cells only / particles only (jobs 32223854, 32223855) | +17 % / +19 % | +26 % / +26 % | +26 % / +25 % | +23 % / +21 % | +14 % / +16 % | +16 % / +18 % |
| R8 box in float by `__reduce_max_sync` (jobs 32224849, 32225604) | +14 % | +19 % | +22 % | +18 % | +10 % | +13 % |
| the bounds compiled out, only the clip's check for a vertex past its kept end (job 32224057) | +3 % | +5 % | +3 % | +3 % | +2 % | +3 % |

With the R8 box in use the work falls as counted (job 32222999: particles read 76 to 31 jittered, 103 to 75 uniform; clips 48 to 39 uniform; no cell sent to the thread kernel), yet the time rises. Nsight Compute (job 32224827, uniform): 4.6 % more instructions, but stalls for instruction fetch (`no_instruction`) rise from 28 % to 43 % of samples, and local loads from 175M to 258M (stack frames of 176 to 208 bytes become 192 to 256, registers capped at 96). The warp kernel is limited by its instruction cache and registers, so any test added to the walk costs more than the work it removes; even the variant with the bounds compiled out is 2 to 5 % slower. Lattice input, where no grid cell is skipped, shows the fixed cost: 10 to 22 %.

Rigour of the variants: a bound skipped a grid cell or particle only with a margin above rounding (the cell widened by 64 ε of the longest side; the ball box widened by 2^-14 R, above the rounding of 64 later cuts, which stay in the hull of the current vertices); a cut whose new vertex lies past its kept end (that end within the tolerance outside) would send a cell that skipped anything to the thread kernel. None of this is in the library: the branch keeps the counters only, and the plain build's kernel is the same SASS as main's.

### Split and batched clipping: gather, clip and faces in kernels of their own (2026-11-12)

Branch `clip-split`, `shell_voronoi_rounds.hpp`; one A100 on `gpu1` at 1305 MHz throughout, 2,097,152 cells unless noted, main's warp kernel in the same jobs. Script `scripts/clip_split_a100.sh`; logs in `jobs/` of the `voronoi-cpp-split` worktree on Raven. `VORONOI_CLIP=split|rounds` chooses the prototype (with `VORONOI_CLIP_TAKE`, `_BALLS`, `_APART`, `_BLOCK`, `_STATS`); without it the build is main's.

**The designs.** Both keep the cell between kernels in device memory (vertices compacted, planes, radius: up to 3 KB a cell, cells in chunks of 2^20). Round 0 lists every particle of the 3 × 3 × 3 grid cells around the home cell, and the clip kernel clips the list from the starting cube, nearest first per 32. A cell is certified there if the walk's 2R test holds or every vertex ball lies inside the block (P1's stop). Later rounds walk the stencil on from where the last stopped and list only particles that can still cut the stored cell: within 2R (`+b0`), also inside the box around the vertex balls (`+b1`, R8, the default) or inside a ball (`+b2`, P1). *Split* (design 1) lists the rest in one gather (up to 128 a cell, a full list resumes mid-batch in the next round); *rounds* (design 2) ends a round with the batch of 32 grid cells that brings the list to `take`. `+apart` (the default) runs the face walk and the outputs (`warp::finish`, now shared with main's kernel) in a third kernel. Plane and vertex overflows go to the thread kernel, as from main's kernel.

**Rate** (median of 2 × 5 rebuilds, `construct_ms`, job 32234217), M cells/s and against main:

| design | jittered | uniform | clustered | halo | lattice | wave |
|---|---|---|---|---|---|---|
| main (origin/main binary) | 38.7 | 19.2 | 15.0 | 13.7 | 48.7 | 37.2 |
| main's kernel, this branch | 38.5 (−1 %) | 19.1 (0 %) | 15.0 (0 %) | 13.7 (0 %) | 48.8 (0 %) | 37.0 (−1 %) |
| rounds of 32, R8 box | 34.7 (−10 %) | **19.8 (+3 %)** | **16.6 (+11 %)** | **14.8 (+8 %)** | 46.1 (−5 %) | 34.0 (−9 %) |
| rounds of 64, R8 box | 34.7 (−10 %) | 19.8 (+3 %) | 16.5 (+10 %) | 14.6 (+7 %) | 46.1 (−5 %) | 34.0 (−9 %) |
| split, R8 box | 34.7 (−10 %) | 19.5 (+2 %) | 16.0 (+7 %) | 14.3 (+4 %) | 46.1 (−5 %) | 34.0 (−9 %) |
| split, 2R only | 34.7 (−10 %) | 18.4 (−4 %) | 15.7 (+4 %) | 13.3 (−3 %) | 46.1 (−5 %) | 34.0 (−9 %) |
| rounds of 32, P1 balls | 34.3 (−11 %) | 14.6 (−24 %) | 13.5 (−10 %) | 12.2 (−11 %) | 46.1 (−5 %) | 34.0 (−9 %) |
| split, P1 balls | 34.4 (−11 %) | 13.5 (−29 %) | 12.4 (−17 %) | 11.1 (−19 %) | 46.1 (−5 %) | 34.0 (−9 %) |

At 256³ (16,777,216 cells, one call of 5 rebuilds, job 32234221) rounds of 32 with the R8 box give 34.8 against 38.8 M cells/s jittered (−10 %), 20.2 against 19.5 uniform (+3 %), 17.5 against 16.3 clustered (+7 %), 16.3 against 15.8 halo (+4 %).

**Work per cell** (job 32234218; main from job 32221981), mean (p99):

| input | particles read: main, rounds R8, rounds P1 | clips: main, rounds R8, rounds P1 | cuts (rounds) | rounds |
|---|---|---|---|---|
| jittered | 76 (80), 26 (35), 26 (30) | 21.9 (25), 21.9 (25), 21.9 (25) | 16.0 | 1.04 |
| uniform | 103 (176), 82 (137), 62 (112) | 48.0 (92), 37.5 (70), 30.6 (50) | 17.0 | 2.25 |
| clustered | 112 (238), 84 (165), 67 (130) | 50.7 (106), 40.9 (77), 34.5 (69) | 18.4 | 2.26 |
| halo | 115 (440), 84 (189), 66 (131) | 53.6 (210), 41.3 (94), 33.8 (70) | 18.3 | 2.35 |

**Nsight Compute** (job 32234219; rounds of 32 with the R8 box, summed over the rounds of one build; main's thread-kernel pass for overflows is left out of both, 0.1 to 15 ms):

| input | kernel | ms | registers | local loads / cell | DRAM B/cell | instructions / cell | stall: no instruction | stall: long scoreboard | warps active |
|---|---|---|---|---|---|---|---|---|---|
| jittered | main | 54.2 | 96 | 59 | 810 | 9725 | 6.1 % | 6.0 % | 31 % |
| | gather / clip / faces | 5.0 / 43.6 / 11.3 | 64 / 96 / 95 | 18 / 0 / 5 | 544 / 2059 / 2321 | 625 / 7914 / 1553 | 1.7 / 3.1 / 2.0 % | 62 / 6 / 39 % | 50 / 31 / 31 % |
| uniform | main | 107.2 | 96 | 84 | 1679 | 15258 | 28.4 % | 4.9 % | 31 % |
| | gather / clip / faces | 23.9 / 64.4 / 14.5 | 64 / 96 / 95 | 84 / 0 / 5 | 1989 / 5963 / 3351 | 3687 / 10673 / 1571 | 1.8 / 3.0 / 1.6 % | 48 / 16 / 52 % | 50 / 31 / 31 % |
| clustered | main | 133.6 | 96 | 99 | 1595 | 17618 | 31.9 % | 7.0 % | 31 % |
| | gather / clip / faces | 35.7 / 70.0 / 14.9 | 64 / 96 / 95 | 127 / 0 / 5 | 2305 / 6087 / 3416 | 4749 / 11641 / 1596 | 1.7 / 3.0 / 1.6 % | 57 / 15 / 53 % | 50 / 31 / 31 % |
| halo | main | 136.5 | 96 | 109 | 1601 | 18228 | 30.7 % | 7.4 % | 31 % |
| | gather / clip / faces | 39.5 / 71.4 / 15.3 | 64 / 96 / 95 | 138 / 0 / 5 | 2565 / 6397 / 3453 | 5066 / 11707 / 1600 | 1.7 / 3.0 / 1.7 % | 57 / 16 / 53 % | 48 / 31 / 31 % |
| lattice | main | 42.7 | 96 | 59 | 417 | 7223 | 11.7 % | 7.7 % | 31 % |
| | gather / clip / faces | 4.6 / 30.2 / 10.3 | 64 / 96 / 95 | 16 / 0 / 5 | 447 / 1531 / 1084 | 572 / 5347 / 1482 | 1.7 / 3.3 / 3.0 % | 62 / 9 / 38 % | 50 / 31 / 31 % |
| wave | main | 56.4 | 96 | 59 | 818 | 10145 | 5.7 % | 5.7 % | 31 % |
| | gather / clip / faces | 4.6 / 45.5 / 11.2 | 64 / 96 / 95 | 16 / 0 / 5 | 448 / 1927 / 2348 | 572 / 8310 / 1563 | 1.7 / 3.1 / 2.0 % | 62 / 5 / 39 % | 50 / 31 / 31 % |

The smaller kernels do what was hoped of them: the clip kernel spills nothing and its instruction-fetch stalls fall from 28 to 32 % to 3 %. But **clipping alone is most of main's time**: on jittered input, where the walk takes no clip away, the clip kernel without walk and without faces takes 43.6 of main's 54.2 ms and the face walk 11.3 more, so no split of the walk can gain there. Keeping the cell in memory costs 3 to 12 KB of DRAM traffic a cell over the three kernels (main: 0.4 to 1.7 KB; at most 13 % of the A100's bandwidth in any of them). On unstructured input the rounds clip 20 to 23 % less and win 3 to 11 %. P1's balls cut the clips further (uniform 30.6), but testing each particle against every vertex costs the gather more than the clips save; the box around the balls is the better trade. Capping the clip kernel at 64 registers (8 blocks per SM) made it 4 % faster but spilled the face walk (+43 %); the face walk inside the clip kernel was 2 to 5 % faster than apart in fenced phase times (jobs 32231987, 32232097), not timed in the rate jobs.

**The exact start** (clipping with rings and `tet_start::build`, `start_ms` of the measurement build, median of 5, job 32234275), M cells/s: main 16.1, 7.6, 6.8, 8.5, 7.0, 4.0 against rounds of 32 with the R8 box 17.0, 9.0, 7.9, 10.4, 7.2, 4.0 (jittered, uniform, clustered, halo, lattice, wave), with the same bad tetrahedra and patched cells as main on every input (0, 129, 134, 0, all, all). In this build main's kernel carries the counters' code (rings clipping 69.6 ms jittered against 57.8 in the plain build, job 32222228), so these gains are upper bounds.

**Exactness.** The mesh after the exact start is the same: every particle's neighbour set and the bits of every volume and centroid agree with main's on all six inputs, for split and rounds (`--dump-cells`, job 32234220). `cells_checksum` and `geometry_checksum` differ (job 32232860): the clipping writes each face ring from a vertex and in a face order that follow the order of the cuts, the tetrahedra and faces are numbered from the rings, and after two steps the repairs flip in another order. Identical checksums need the rings written in a canonical rotation and face order, in main's kernel too. A first version listed only part of round 0's block when that list filled and resumed with other lanes (36088 bad tetrahedra on clustered input, all patched by the start); the rates above are after the fix.

Rigour: a later gather drops a particle only outside the box around the vertex balls of the stored cell, widened by 2^-6 R and 64 ε of the longest side (balls: by the margins of the P1 section); later cuts stay in the hull of the stored vertices, except a cut past its kept end, after which the cell lists by 2R again. Round 0's stop: every vertex ball inside the 3 × 3 × 3 block by 64 ε of the longest side and 2^-30 R, and only if the whole block was listed.

### Step kernels at today's bytes (2026-11-12)

Branch `step-kernels` against main 5d23b26 (with the re-sort, layout off, and the #48 fix), one A100 at 1305 MHz application clock, double, jittered input, median of steps 2 to 10 over two interleaved runs of each build (scripts `scripts/ab_step_a100.sh`, `scripts/ab_step_tables.py`; logs in `build-cuda/jobs` of the `voronoi-cpp-step` worktree on Raven). The target was the bandwidth ceiling of [measure_2026-11-12.md](measure_2026-11-12.md) at today's bytes: 434 M cells/s for the step at 0.03 spacings, 320 with `update_cells()`, 259 at 0.1. Nothing stored changed.

| M cells/s | main | step-kernels | gain | ceiling (share reached) |
|---|---|---|---|---|
| step, 0.03 / 0.1 / 0.3 spacings, 128³ (job 32231679) | 194.0 / 113.9 / 56.4 | 204.5 / 126.4 / 63.6 | +5.4 / +11.0 / +12.8 % | 434 / 259 / – (47 / 49 %) |
| step + `update_cells()`, same | 144.0 / 90.4 / 49.9 | 149.6 / 98.2 / 55.5 | +3.9 / +8.6 / +11.2 % | 320 at 0.03 (47 %) |
| step, 0.03 / 0.1 / 0.3, 256³ (job 32231432) | 264.2 / 177.6 / 93.6 | 280.7 / 194.1 / 107.6 | +6.3 / +9.3 / +15.0 % | |
| step + `update_cells()`, 256³ | 187.3 / 133.2 / 77.6 | 195.5 / 142.2 / 86.9 | +4.4 / +6.8 / +12.0 % | |

On main c505cc6 (before #48) the same changes gave +5.3 / +10.6 / +12.9 % (job 32230977) and +6.8 / +10.4 / +12.8 % at 256³ (job 32230698); on a `gpudev` node that ran slower for both builds +5.8 / +9.8 / +11.7 % (job 32231522). Bits: `geometry_checksum` (cell volumes and centroids) and a numbering-free face checksum (owner, neighbour, area and centroid bits, faces sorted by pair) are identical to main at every step of 0.03, 0.1 and 0.3 spacings, jittered and clustered, 128³ (job 32231523 on 5d23b26, and 32230464, 32230931 on c505cc6; 30 steps each); the start's `cells_checksum` too. The per-step `cells_checksum` hashes face numbers, which follow the repair's slot order (atomics): it differs between two runs of main itself (job 32225953), so it cannot compare builds. Peak device memory is unchanged: 1998.29 B/cell over steps at 0.03 spacings and 2028.37 at 0.3, both builds (job 32231678). A100 `ctest`: 22 of 22 pass (job 32231298).

Each lever on its own, 128³, against the build before it in the same job (step rate at 0.03 / 0.1 spacings):

| lever | job | step | kernel |
|---|---|---|---|
| One wait per flip round: when the work and stuck lists hold 4 failing triangles per listed tetrahedron, `plan` and `apply` run over that bound and their threads past the device count return; the count is read with the apply step's counters. The screen's count read is reused for the repair's first round | 32225960 (Nsight Systems), 32225565 | `update()` wall 11.15 → 10.96 ms (+1.7 %) at 0.03, 19.43 → 19.33 ms (+0.5 %) at 0.1; synchronisations 26.6 → 20.7 and 31.7 → 25.6 | |
| Launch bounds: `faces` at most 80 registers (128 threads, 6 blocks per SM), `screen` at most 64 (128, 8) | 32225763 | +3.8 / +3.8 % | `faces` 2.95 → 2.74 ms, `screen` 2.65 → 2.50 ms at 0.03 |
| Warp-aggregated counters (`tet_mesh::claim`): one atomic per group of threads on a shared counter (dirty lists, work list, stuck list, freed slots, created tetrahedra, ring pool) | 32225953 | −0.1 / +2.6 % | `apply` 3.24 → 2.83 ms at 0.1 |
| `dirty_faces` with a thread per edge of each touched tetrahedron (was a thread per tetrahedron, six walks each) | 32225953 | +1.9 / +4.4 % | `dirty_faces` 0.68 → 0.42 ms at 0.03, 2.38 → 1.22 ms at 0.1 |

Tried and left out:

| lever | job | result |
|---|---|---|
| `find`, `plan`, `apply` capped at 64 or 80 registers | 32225408 | slower: they spill; `find` 0.46 → 0.72 to 0.76 ms at 0.03, the step 3 to 7 % slower. At 128 registers no change |
| `faces` at 64 registers | 32225408 | `faces` 4 % slower (spills) |
| Winners of the vote compacted (a kernel lists them, 2→3 and 3→2 flips apart, in the work list's room) before `apply` | 32225565, 32230610 | +1.0 / +0.9 % alone, but +0.3 / −2.5 % on top of the levers above: `apply` 1.08 → 0.89 ms, the extra kernel 0.27 ms |
| The dirty-face count kept on the device: `append_rings` over 6 per touched tetrahedron, one wait instead of two in `update_face_rings` | 32226509 (Nsight Systems) | `update()` wall 0.8 % (0.03) and 1.8 % (0.1) slower: the wider launch costs more than the wait |

What is left between the step and its ceiling (0.03 spacings, 128³). Nsight Systems (job 32231002, a `gpudev` node slower for both builds): per `update()` 44.4 → 48.0 launches, 26.6 → 20.7 synchronisations, kernel time 11.21 → 10.72 ms, host gap 1.12 → 0.97 ms (at 0.1: 19.97 → 18.29 ms of kernels, gap 1.30 → 1.12 ms). Per kernel, the time now (Kokkos Tools, job 32230610) against its bytes at 80 % of peak ([measure_2026-11-12.md](measure_2026-11-12.md)): `screen` 2.17 against 0.89 ms, `faces` 2.42 against 1.72, `apply` 1.08 against 0.24, `plan` 0.91 against 0.13, `face_numbers` 1.16 against 0.71, `append_rings` 0.71 against 0.35, `find` 0.48 against 0.12, `dirty_faces` 0.40 against 0.36: about 4.8 ms of kernel time and 1 ms of host gaps over the ceiling's 4.8 ms. Why it stays: `screen` and `faces` gather a 32-byte row per corner or ring entry from scattered tetrahedra and are bound by L1/L2 transactions and latency, not by registers any more; the repair's `plan`, `find` and `apply` are one thread per flip with long, divergent, dependent chains (the exact predicates' 128- and 256-bit fallbacks keep `plan` and `find` at 152 to 168 registers, and capping them spills); `face_numbers` is a scan whose result (the face count) the host must read before the next launches, as are the counts of each flip round. The next steps are structural: a warp per flip or per ring walk (K1), fewer bytes per flip (K2), face numbers kept for untouched tetrahedra (E, needs `number_faces`), and the count read-backs replaced by a device-side queue (R1).

## Removed, and where to find it

Scripts and files nothing maintained uses; each line names the last commit that had it (`git show <commit>:<path>`).

- `scripts/flow_table.py`, tables of `distortion_test --print` logs for research_notes/mesh_tests_2026-11-05.md: 61e9914.
- `reports/hydro_stage3_blast128.png`, `hydro_stage3_sedov128.png`, `hydro_stage3_sedov256.png`, hydro figures from before the split that nothing referenced: 61e9914.
