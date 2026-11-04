# PROTEUS against our Voronoi mesh: controlled rerun (2026-11-04)

Private benchmark note; not for the README or any public document. Black box only: PROTEUS's
source was not read, cloned or used; only the binary, its logs and its outputs. Mesh-stage kernel
throughput on one A100: it says nothing about accuracy per GPU time of the two codes.

Everything is in `build-pcmp/` (scripts `job_*.sh`, tools `tools/`, per-round logs `runs/timed/<job>/`).

## What was run

- PROTEUS: `/raven/u/uli/proteus-bench/ProteusGPU`, Version 0.8, commit c04306f, identical to upstream
  HEAD of lucas56098/ProteusGPU (GitHub compare ahead 0, behind 0; last push 2026-10-07). Not rebuilt.
  gcc/15 hdf5-serial/1.12.2 cuda/13.0, `OMP_NUM_THREADS=18`.
- Ours: `git archive 78d5f64`, built in a Slurm job (`build-pcmp/src-tree`, Release, Kokkos
  `/u/uli/kokkos-cuda`). The library is unmodified; `tools/pcmp_bench.cpp` (scratch, not in `src/`)
  adds reading point files and a timer per build. `voronoi_bench rebuild <n> <kind> warp 5` (pristine)
  agrees with it (39.4 / 19.7 / 15.4 / 14.1 M cells/s against 36.8 / 19.2 / 15.0 / 13.8 with transfers).
  The `warp-double` selector of the old script selects nothing at 78d5f64 (substring match on
  thread, exact, warp); `warp` is the right word now.
- Jobs: alternating rounds, same job, node and GPU, odd rounds PROTEUS first, even rounds ours first.

| job | node | GPU UUID | inputs | rounds |
|---|---|---|---|---|
| 31881326 | ravg1199 | GPU-7ddbf18c-2a69-9c7e-bfda-b7373489843f | jitter_128, random_128 | 4 |
| 31881327 | ravg1199 | GPU-6b17a233-7aa6-ac8d-95c4-8cb34ef53a49 | clustered_128, halo_128 | 3 |
| 31884464 | ravg1130 | GPU-28da9f69-3bea-da83-dcab-76527863ea08 | jitter_195 | 3 |
| 31885032 | ravg1041 | GPU-19b1e89a-1f9b-a81c-5439-c1cabe3fd464 | random_195 | 3 |

The first two jobs ran at the same time on one node: own GPU, own 18 cores (0-17, 18-35). All A100-SXM4-40GB,
Xeon 8360Y, driver 580.178.04. SM clock 1305 MHz in every busy nvidia-smi sample of every run of both codes
(application clock; maximum 1410), memory 1215 MHz, 37-46 C, 190-258 W, no thermal or power throttle bit
(only the idle bit between runs). Sampling: `nvidia-smi` 2 Hz and `dmon` 1 Hz during all runs, no profiler.

## Inputs (item 1)

No generator script for `ics/` was found. Compared directly:

- clustered_128, halo_128: the IC is our generator's point set, same order, up to the 2^30 grid
  (max difference 9.3e-10). Same points.
- jitter_128/195, random_128/195: another random realisation, not our points (nearest match 1e-3 and
  more away). Same distribution: nearest-neighbour statistics agree to the third digit
  (jitter 0.899/0.042 spacings mean/std both; random 0.554/0.20).

So ours now runs on PROTEUS's exact points read from the ICs. Box: unit cube, periodic (at build 0 on jitter the
flux count equals our directed face count exactly, which fails if either is not periodic). PROTEUS writes
snapshots in its own order, so the order is its own, not the IC's.

## PROTEUS does not hold still: three things the old comparison missed

1. Time stepping: all inputs run to at least 240 / 209 / 192 / 120 steps (100 s limit, jitter / random /
   clustered / halo; 135 / 121 at 195^3 in 200 s) and did not crash. Earlier short runs were a choice of
   `time_end`. One mesh per step. Timing runs have 28 builds in the loop plus the BEGRUN build.
2. Cost depends on how relaxed the mesh is. ICs have rho = 1, e = 0.9, |v| = 1e-6, and cells drift to their
   centroids at up to the sound speed, so 'slow tier' falls with time and MESH with it: random_128
   1004 ms at build 1, 350 ms by build 25 (slow tier 63 % to 0.7 %); clustered 1108 to 439 ms (67 to 7.6 %);
   halo 1324 to 844 ms (70 to 36 %, still falling: 516 ms at step 118); jitter flat at 297 ms (0.007 %).
   Late in the discovery runs all inputs approach 300-350 ms (5.8-7 M cells/s at slow tier ~1 %), halo slower.
   The old table's means (512 ms random etc.) were a mix of these.
3. Displacement per step, from snapshots of the same run: jitter rms below 1e-4 spacings; random 0.037 at the
   start, 0.001 late; clustered 0.01; halo 0.003 mean spacings; relative to each cell's nearest neighbour the
   median is 0.044 / 0.028 / 0.006 early, 99th percentile 0.06-0.14, maximum 0.34-0.46 (the CFL limit acts on
   the smallest cells). Ours replays exactly these displacements (below).

## Replay of PROTEUS's own trajectory

A snapshot every step forces `dt` to the output cadence (`dt` is clipped to output times), so a separate
run with output_dt below the CFL step (1.5e-4 random, 4e-5 clustered, 1e-5 halo, 1e-4 random_195) gives
positions at closely spaced times. For each step of the free run the nearest snapshot in time was taken
(`tools/mk_traj.py`), particle identity kept through PROTEUS's reordering by x_new - v_mesh dt = x_old
(matches to 2e-16). The chosen sets reproduce the free run's slow-tier percentages (random 63.2/62.7, 33.9/33.0,
4.75/4.84; clustered 49.0/49.3; halo 59.4/59.5). So build k of ours and of PROTEUS are nearly the same point set
(time differs by at most half a sampling step), and the persistent step moves as far as PROTEUS's cells do.

## Timer meaning (item 4)

`profile.hdf5` (`per_step`) gives every timer for every step. Wall clock between `SIM: Step` lines, timestamped
on arrival, against `TOTAL.HYDRO`: median difference 0.03-0.14 ms, so nothing is hidden outside the timers.
Between the two flux lines of a step the log spends MESH plus the second flux pass: MESH covers the whole mesh event
including the CPU fallback (`built on the CPU=117`) and the larger-ball rounds. MESH is 74-90 % of a step.
PROTEUS's cost does not follow displacement (jitter hardly moves and pays 297 ms), so from outside it is a full
rebuild each step. Not established: whether face areas are finished inside MESH or inside FLUX (98 ms a step).
Hence the whole-step column.

Our timers run on the host from a filled host array to a fence after the last kernel: `deep_copy` to the device,
snap, everything to the listed output. First build of a process: allocations and first touch included. Warm builds
reuse buffers as PROTEUS appears to. Ours has no hydro in it, so only PROTEUS has a whole-step number.

PCIe (`dmon`, 1 Hz): PROTEUS median 0-2 MB/s, p90 9-31 MB/s each way (halo bursts to 360 MB/s, the CPU rounds). Its CPU
time is about its wall time (user+sys / wall 0.97-1.1; 1.6 on halo). So on Raven it does not look limited by PCIe
data movement: the description's GH200 optimisation may matter less than feared, or for other reasons. GH200
itself could not be tested; numbers below are A100/PCIe only.

## Results, M cells/s (higher is better)

PROTEUS = `HYDRO/MESH`, builds 1-27 after BEGRUN, median per round, median over rounds. Ours = same point
sets (replay). Ratio: build-by-build PROTEUS time / ours, median [lowest-highest build]. Spread of the median over
rounds: PROTEUS at most 2.4 %, our clipping 0.5 %, persistent step 6 %, exact rebuild 7 % (`tools/summary.py`).

| input | PROTEUS MESH | PROTEUS whole step | ours clipping rebuild | ratio | ours exact rebuild | ratio | ours persistent step | ratio |
|---|---|---|---|---|---|---|---|---|
| jitter 128^3 | 7.05 | 5.27 | 36.2 | 5.1 [4.4-6.6] | 7.67 | 1.09 [0.92-1.48] | 118 | 16.8 [7.2-21] |
| random 128^3 | 5.73 | 4.53 | 25.2 | 4.3 [4.2-8.7] | 7.77 | 1.60 [1.10-4.1] | 75 | 14.2 [9.1-18] |
| clustered 128^3 | 3.80 | 3.24 | 18.3 | 4.8 [4.0-7.9] | 6.99 | 1.93 [1.35-3.4] | 67 | 18.4 [14-27] |
| halo 128^3 | 1.96 | 1.79 | 14.8 | 7.6 [6.2-8.7] | 6.00 | 3.30 [2.4-4.7] | 81 | 41 [25-52] |
| jitter 195^3 | 6.70 | 5.09 | 29.0 | 4.3 [4.2-4.3] | 8.06 | 1.20 [1.16-1.23] | 123 | 18.4 [7.8-18] |
| random 195^3 | 6.08 | 4.77 | 27.3 | 4.5 [4.4-9.2] | 8.45 | 1.39 [1.33-3.6] | 75 | 14.9 [9.4-19] |

Mesh state matters: late builds (23-27, relaxed) give clipping 5.1 / 4.2 / 4.1 / 6.5 / 4.3 / 4.4,
exact rebuild 1.10 / 1.57 / 1.54 / 2.57 / 1.21 / 1.36, step 16.8 / 16.1 / 18.2 / 34 / 18.2 / 16.0.

First build, on the IC points exactly, cold (allocations and first touch in the timer):

| input | PROTEUS BEGRUN mesh | ours clipping | ours exact start |
|---|---|---|---|
| jitter 128^3 | 5.16 (361-511 ms) | 23.2 (one 250 ms outlier) | 7.24 |
| random 128^3 | 1.72 | 16.2 | 5.32 |
| clustered 128^3 | 1.62 | 13.0 | 4.83 |
| halo 128^3 | 1.47 | 12.3 | 4.56 |
| jitter 195^3 | 5.81 | 27.2 | 8.44 |
| random 195^3 | 1.80 | 19.4 | 6.38 |

Warm clipping on the IC itself: 36.8 / 19.2 / 15.0 / 13.8 / 29.1 / 20.5. Warm exact rebuild on the IC: 7.17 / 5.17 /
4.87 / 6.00 / 7.65 / 5.92: on jitter 128^3 this is 1.02 times PROTEUS, a tie.

Whole sequence (first build plus 27 more, each code its natural path: PROTEUS 28 full builds, ours exact start
then 27 steps): 75 / 46 / 47 / 57 / 81 / 51 against 6.82 / 4.29 / 3.23 / 1.93 / 6.66 / 4.42, ratio
11.0 / 10.7 / 14.5 / 29.6 / 12.2 / 11.5.

## Which of ours is the fair comparison

- Persistent step at matched displacement: the fair number for what a moving-mesh run pays per step. It is the
  same job as PROTEUS's per-step MESH: new positions of the same particles in, the exact mesh with faces, volumes,
  centroids and per-cell lists out, on the same displacements, with transfers. Use it with the whole-sequence line,
  since it needs a first mesh that PROTEUS's per-step number does not depend on. On jitter the motion is nearly
  zero, so 17-18 times there is a best case; random, clustered and halo are the informative rows.
- Clipping rebuild: the fair number for algorithm against algorithm from scratch. Both start with no earlier mesh,
  work in floating point and certify cells. Same geometry out, but it stops short of the two-sided per-cell face lists
  (about 7-13 ms more at 2.1M, from `update_cells`), and it is not exact (below): 4-5 times, 7.6 on halo.
- Exact start mesh: not fair as a per-step comparison. It builds what PROTEUS has no need for (tetrahedra, exact
  check and patch, repair state, ring pools) and in a hydro run happens once. It is the fair partner of PROTEUS's
  first build (3 times on 2.1M unrelaxed inputs, 1.4 on jitter), and the lower bound if someone asks 'exact rebuild every
  step', where the two codes are level on jitter (1.02-1.2). The figure of about 7.2 M cells/s in the
  log is this path and must not be read as ours against PROTEUS per step.

## Exactness (item 5)

Ours, same inputs, separate runs (`job_traj.sh`, `job_verify.sh`):

- Exact mesh, all six ICs: PASS: failing 0, missing faces 0, sum of volumes - 1 below 1e-13, volumes against clipping
  within 6e-13. Persistent mesh on the replay (every 7th set taken as one larger step, 4 steps, 128^3 inputs):
  every step PASS. One step (random, stride 7) fell back to a rebuild (stuck 3874); in the timed
  replay none did and one step per random run used the host fallback (7.6 ms).
- Clipping `check_cells`: PASS on five ICs, FAIL on random_128 only (`faces=2*owned:NO`): a face seen from one side,
  rounding level (the clipping lacks 6 of 16.29M faces with areas up to 1e-14 spacings^2; volumes agree to 4e-14).
  Clipping is not an exact mesh. Worth a look on our side.

PROTEUS, from outputs only. Snapshots hold positions, rho, energy, velocity and `v_mesh`, no volumes or faces, so
the sum of volumes against the box cannot be verified directly. Three indirect checks:

1. Faces: flux count of the first half step on the IC mesh against our directed faces (2 x faces). Jitter: equal
   (33368192 both at 128^3; 117964346 against 117964350 at 195^3). Unrelaxed inputs: PROTEUS has more:
   random 34204558 against 32581096 (+5.0 %), clustered +3.6 %, halo +4.0 %, random_195 +3.3 %. The excess shrinks with
   slow tier (random 4.2 % at 63 %, 0.07 % at 0.8 %; halo 2.1 % at 36 %). Exact Poisson-Voronoi has 15.54 faces per cell
   (ours 15.536); PROTEUS has 16.31. Cause not established; extra zero-area faces in the slow tier would fit point 2.
2. Centroids: `v_mesh` - `vel` of the step after the BEGRUN mesh points along our exact centroid offset: angle median
   1e-5 to 4e-5 degrees, maximum 0.01 degrees, over the 91 % of cells that move, so most slow-tier cells are among them.
3. Volumes: the drift speed is exactly 14 eta - 2.1 for 0.15 < eta < 0.2, eta = |centroid offset| / sphere radius of
   our volume, saturating at 0.7 (the sound speed), a fit of six digits from data. On those 200k cells (9.5 %) the
   volume implied by PROTEUS's speed agrees with our exact volume: rms 7e-7 (random), 4e-6 (clustered, halo), worst
   3e-4. This holds at most to the assumption that the rule is this ramp, which its residual supports.

So PROTEUS's cell geometry agrees with the exact mesh to about 1e-5 where it can be tested, a good result for
it; only the extra faces remain. Slow tier: 0.007 % (jitter), 63-71 % at the start of random, clustered, halo.

## Memory (item 6), peak GPU GB

| input | PROTEUS log | PROTEUS nvidia-smi | ours clipping | ours exact rebuild | ours persistent |
|---|---|---|---|---|---|
| jitter 128^3 | 4.75 | 4.87 | 2.69 | 7.4-7.9 | 5.83 |
| random 128^3 | 4.82 | 4.93 | 4.79 | 9.3-9.5 | 7.77 |
| clustered 128^3 | 4.78 | 4.82 | 4.79 | 9.5-9.9 | 7.74 |
| halo 128^3 | 4.79 | 4.86 | 4.79 | 9.2-9.3 | 7.68 |
| jitter 195^3 | 16.4 | 12.2 | 5.90 | 23.3 | 16.8 |
| random 195^3 | 16.6 | 12.1 | 8.01 | 24.1-24.7 | 18.8 |

PROTEUS's figures include its hydro state and ours do not, so PROTEUS uses less memory than ours even before ours adds hydro arrays. nvidia-smi at 2 Hz
can miss short peaks (195^3: 12.2 sampled, 16.4 logged). A hydro on our mesh also pays for its own arrays.

## Not established

- Volumes and faces of PROTEUS directly (no output has them). Cause of the extra fluxes.
- What of the face geometry falls in MESH rather than FLUX. If some falls in FLUX, MESH flatters PROTEUS slightly; the
  whole-step column bounds that.
- GH200. Nothing here applies to it.
- Our figures cover the mesh only. No PROTEUS-sized hydro step of ours is in this comparison, and neither code's accuracy.
- Replay sets come from a run with a different `dt` sequence; slow tier and displacement match, positions are not
  bit-identical to the timed run's. Build 0 (the IC) is bit-identical.
- The steady state at very long times: 27 builds cover the relaxation of random and most of clustered, not halo.
