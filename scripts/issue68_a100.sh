#!/bin/bash
# Issue #68 (repair kernels plan and find: registers and occupancy) on one A100, from builds of
# scripts/issue68_build.sh in <dir> (voronoi_bench_<tag>, build-<tag>). Short jobs (gpudev), one mode each:
#   sbatch -o <log dir>/%x-%j.out scripts/issue68_a100.sh <dir> <mode> <tag>...  (SIZES="2097152" for one size)
# ctest <tag>:    the ctest suite of build-<tag> on the A100
# kernels <tags>: fenced per-kernel times of the step, 128³ and 256³, 0.03 / 0.1 / 0.3 spacings, six steps
# rates <tags>:   step rates alternating, the same sizes and spacings, six steps, two rounds
# bits <tags>:    checksums on seven inputs at three spacings (128³), and every step of the last tag verified
# ncu <tags>:     Nsight Compute of step 3's update() kernels, named by label: registers, occupancy, local memory, stalls
#SBATCH -J i68
#SBATCH -p gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
dir=$(realpath "$1")
mode="$2"
shift 2
tags=("$@")
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader -l 5 >"$dir/clock-$SLURM_JOB_ID.csv" &
clock=$!
run() {  # run <tag> <args...>: one bench run, its lines prefixed
    local tag="$1"
    shift
    timeout 600 "$dir/voronoi_bench_$tag" "$@" --no-start 2>&1 |
        grep -E "^(gpuflips|geometry_checksum|verify|refused|kernel:)" | sed "s#^#$tag $* | #"
}
case "$mode" in
ctest)
    ctest --test-dir "$dir/build-${tags[0]}" --output-on-failure 2>&1 | tail -30
    ;;
kernels)
    for n in ${SIZES:-2097152 16777216}; do
        for d in 0.03 0.1 0.3; do
            for t in "${tags[@]}"; do run "$t" step "$n" jittered "$d" 6 --kernels; done
        done
    done
    ;;
rates)
    for n in ${SIZES:-2097152 16777216}; do
        for d in 0.03 0.1 0.3; do
            for rep in 1 2; do
                for t in "${tags[@]}"; do run "$t" step "$n" jittered "$d" 6; done
            done
        done
    done
    ;;
bits)
    for kind in jittered uniform clustered halo lattice wave cosmicweb; do
        for d in 0.03 0.1 0.3; do
            for t in "${tags[@]}"; do run "$t" step 2097152 "$kind" "$d" 4 --checksum; done
        done
    done
    last="${tags[-1]}"
    for kind in jittered clustered halo lattice; do
        for d in 0.03 0.1 0.3; do run "$last" step 262144 "$kind" "$d" 3 --verify; done
    done
    ;;
ncu)
    NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
    HW=gpu__time_duration.sum,launch__registers_per_thread,launch__block_size,launch__grid_size
    HW+=,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active
    HW+=,smsp__thread_inst_executed_per_inst_executed.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active
    HW+=,smsp__inst_executed.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum
    HW+=,dram__bytes_read.sum,dram__bytes_write.sum
    for st in long_scoreboard short_scoreboard math_pipe_throttle lg_throttle mio_throttle branch_resolving no_instruction \
        wait barrier; do
        HW+=",smsp__warp_issue_stalled_${st}_per_warp_active.pct"
    done
    dcgmi profile --pause 2>/dev/null
    for n in ${SIZES:-2097152 16777216}; do
        for d in 0.03 0.1 0.3; do
            for t in "${tags[@]}"; do
                # Every kernel of step 3's update(), named by its Kokkos label (the bench's NVTX ranges).
                timeout 300 "$NCU" --target-processes all --clock-control none --nvtx --nvtx-include "s3_update/" \
                    --print-nvtx-rename kernel --metrics "$HW" --csv --page raw "$dir/voronoi_bench_$t" step "$n" \
                    jittered "$d" 3 --no-start --nvtx >"$dir/ncu_${t}_${n}_$d.csv" 2>"$dir/ncu_${t}_${n}_$d.err"
                echo "ncu $t $n $d exit $?"
            done
        done
    done
    dcgmi profile --resume 2>/dev/null
    ;;
esac
kill $clock
awk -F, '{print $2}' "$dir/clock-$SLURM_JOB_ID.csv" | sort | uniq -c
