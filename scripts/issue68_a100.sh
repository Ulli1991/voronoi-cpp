#!/bin/bash
# Issue #68 (repair kernels plan and find: registers and occupancy) on one A100, against main:
#   sbatch -o <log dir>/%x-%j.out scripts/issue68_a100.sh <ref source tree> <build root> <mode> [<ctest source tree>]
# mode base: main alone, its repair kernels at 0.03 / 0.1 / 0.3 spacings, 128³ and 256³ (fenced per-kernel times,
#            Nsight Compute registers, occupancy, local memory, DRAM bytes), and the step rates; with a fourth
#            argument, also that tree's ctest on the A100.
# mode ab:   main (ref) against this checkout (new): ctest of new, checksums, step rates alternating, the same ncu.
#SBATCH -J i68
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=01:30:00
set -uo pipefail
ref_src=$(realpath "$1")
bin="$2/job-$SLURM_JOB_ID"
mode="$3"
ctest_src="${4:-}"
here=$(pwd)
mkdir -p "$bin"
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
configure() {  # configure <source> <build dir>
    cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
        -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper -DCMAKE_CXX_EXTENSIONS=OFF >"$2.configure.log" 2>&1
}
tags=(ref)
[[ $mode == ab ]] && tags=(ref new)
echo "== ref $(cat "$ref_src/REF" 2>/dev/null)$([[ $mode == ab ]] && echo ", new $(git log --oneline -1 | cut -c1-60)$(git diff --quiet HEAD -- src || echo ' +changes')")"
configure "$ref_src" "$bin/build-ref"
cmake --build "$bin/build-ref" --target voronoi_bench --parallel 6 >"$bin/ref.build.log" 2>&1 &
if [[ $mode == ab ]]; then
    configure "$here" "$bin/build-new"
    cmake --build "$bin/build-new" --parallel 12 >"$bin/new.build.log" 2>&1
fi
if [[ -n "$ctest_src" ]]; then
    configure "$ctest_src" "$bin/build-ctest"
    cmake --build "$bin/build-ctest" --parallel 12 >"$bin/ctest.build.log" 2>&1
fi
wait
grep -E " error|error:" "$bin"/*.build.log | head
for t in "${tags[@]}"; do cp "$bin/build-$t/voronoi_bench" "$bin/voronoi_bench_$t"; done
if [[ -n "$ctest_src" ]]; then
    echo "== ctest of $(git -C "$ctest_src" log --oneline -1 2>/dev/null | cut -c1-60)"
    ctest --test-dir "$bin/build-ctest" --output-on-failure 2>&1 | tail -30
fi
if [[ $mode == ab ]]; then
    echo "== ctest (new)"
    ctest --test-dir "$bin/build-new" --output-on-failure 2>&1 | tail -30
fi
run() {  # run <tag> <args...>: one bench run, its lines prefixed
    local tag="$1"
    shift
    timeout 900 "$bin/voronoi_bench_$tag" "$@" --no-start 2>&1 |
        grep -E "^(gpuflips|geometry_checksum|verify|refused|kernel:)" | sed "s#^#$tag $* | #"
}
nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader -l 5 >"$bin/clock.csv" &
clock=$!
if [[ $mode == ab ]]; then
    echo "== verify (new)"
    for kind in jittered clustered halo lattice; do
        for d in 0.03 0.1 0.3; do run new step 262144 "$kind" "$d" 4 --verify; done
    done
    echo "== bits"
    for kind in jittered uniform clustered halo lattice wave cosmicweb; do
        for d in 0.03 0.1 0.3; do
            for t in "${tags[@]}"; do run "$t" step 2097152 "$kind" "$d" 5 --checksum; done
        done
    done
fi
echo "== kernels (fenced)"
for n in 2097152 16777216; do
    for d in 0.03 0.1 0.3; do
        for t in "${tags[@]}"; do run "$t" step "$n" jittered "$d" 10 --kernels; done
    done
done
echo "== rates"
for n in 2097152 16777216; do
    for d in 0.03 0.1 0.3; do
        for rep in 1 2 3; do
            for t in "${tags[@]}"; do run "$t" step "$n" jittered "$d" 10; done
        done
    done
done
kill $clock
awk -F, '{print $2}' "$bin/clock.csv" | sort | uniq -c
echo "== ncu"
NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
HW=gpu__time_duration.sum,launch__registers_per_thread,launch__block_size,launch__grid_size,launch__occupancy_limit_registers
HW+=,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active
HW+=,smsp__thread_inst_executed_per_inst_executed.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum
HW+=,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,dram__bytes_read.sum,dram__bytes_write.sum
for st in long_scoreboard short_scoreboard math_pipe_throttle lg_throttle mio_throttle branch_resolving no_instruction wait barrier; do
    HW+=",smsp__warp_issue_stalled_${st}_per_warp_active.pct"
done
dcgmi profile --pause 2>/dev/null
for n in 2097152 16777216; do
    for d in 0.03 0.1 0.3; do
        for t in "${tags[@]}"; do
            # Every kernel of step 3's update(), named by its Kokkos label (the bench's NVTX ranges).
            timeout 1200 "$NCU" --target-processes all --clock-control none --nvtx --nvtx-include "s3_update/" \
                --print-nvtx-rename kernel --metrics "$HW" --csv --page raw "$bin/voronoi_bench_$t" step "$n" jittered \
                "$d" 3 --no-start --nvtx >"$bin/ncu_${t}_${n}_$d.csv" 2>"$bin/ncu_${t}_${n}_$d.err"
            echo "ncu $t $n $d exit $?"
        done
    done
done
dcgmi profile --resume 2>/dev/null
nvidia-smi --query-gpu=clocks.sm,clocks.applications.graphics --format=csv,noheader
