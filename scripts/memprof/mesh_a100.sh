#!/bin/bash
# voronoi-cpp cases, one group per job, one A100: scripts/memprof/mesh_a100.sh <root> <out> <group>
#SBATCH -J memprof_mesh
#SBATCH -p gpudev,gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
export ROOT="$1" OUT="$2"; group="$3"
mkdir -p "$OUT"
source "$ROOT/voronoi-cpp/scripts/memprof/run_one.sh"
B="$ROOT/voronoi-cpp/build"
hostname; nvidia-smi -L
case "$group" in
small)
    prof mesh128_d03 "$B/voronoi_bench" step 2097152 jittered 0.03 40
    prof mesh128_d3 "$B/voronoi_bench" step 2097152 jittered 0.3 40
    prof rebuild128 "$B/voronoi_bench" rebuild 2097152 jittered warp 3 --no-check
    # the stock tool on one case, against kp_memlog
    log="$OUT/stock128"; mkdir -p "$log"; (cd "$log" && KOKKOS_TOOLS_LIBS="$ROOT/kokkos-tools/profiling/memory-events/kp_memory_events.so" "$B/voronoi_bench" step 2097152 jittered 0.03 40 | tail -1)
    log="$OUT/usage128"; mkdir -p "$log"; (cd "$log" && KOKKOS_TOOLS_LIBS="$ROOT/kokkos-tools/profiling/memory-usage/kp_memory_usage.so" "$B/voronoi_bench" step 2097152 jittered 0.03 40 | tail -1)
    # the code's own tracker, and cudaMemGetInfo
    "$B/voronoi_bench" step 2097152 jittered 0.03 40 --memory | grep -E "^memory|^  " >"$OUT/tracker128_d03.txt"
    ;;
large03)
    prof mesh256_d03 "$B/voronoi_bench" step 16777216 jittered 0.03 20
    "$B/voronoi_bench" step 16777216 jittered 0.03 20 --memory | grep -E "^memory|^  " >"$OUT/tracker256_d03.txt"
    ;;
large3)
    prof mesh256_d3 "$B/voronoi_bench" step 16777216 jittered 0.3 20
    "$B/voronoi_bench" step 16777216 jittered 0.3 20 --memory | grep -E "^memory|^  " >"$OUT/tracker256_d3.txt"
    ;;
rebuild)
    prof rebuild256 "$B/voronoi_bench" rebuild 16777216 jittered warp 1 --no-check
    MEMPROF_FORCE_REBUILD=4 prof forced256 "$B/voronoi_bench" step 16777216 jittered 0.03 8
    prof pancake256 "$B/distortion_test" pancake --no-drift --n=16777216 --d=0.3 --steps=4 --every=0
    ;;
shear128)
    prof shear128 "$B/distortion_test" shear --no-drift --n=2097152 --steps=2000 --every=0 --d=0.3 --seconds=500
    ;;
shear256)
    prof shear256 "$B/distortion_test" shear --no-drift --n=16777216 --steps=400 --every=0 --d=0.3 --seconds=500
    ;;
esac
