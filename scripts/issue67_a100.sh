#!/bin/bash
# Issue #67 (one tetrahedron-centric pass, fixed-topology prototype) on one A100, from a build of
# scripts/issue67_build.sh in <dir> (voronoi_bench_<tag>). Short jobs, one mode each:
#   sbatch -o <log dir>/%x-%j.out scripts/issue67_a100.sh <dir> <mode> <tag>  (SIZES="2097152" for one size)
# time: the pass (median of 7) and its differences from the mesh, with the step's fenced kernel times, jittered and
#       halo, 0.03 and 0.1 spacings, three steps
# ncu:  Nsight Compute of step 3's update() and update_cells() kernels and of the pass (NVTX ranges): time, DRAM bytes,
#       registers, occupancy
#SBATCH -J i67
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
dir=$(realpath "$1")
mode="$2"
tag="$3"
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader -l 5 >"$dir/clock-$SLURM_JOB_ID.csv" &
clock=$!
case "$mode" in
time)
    for n in ${SIZES:-2097152 16777216}; do
        for kind in jittered halo; do
            for d in 0.03 0.1; do
                timeout 300 "$dir/voronoi_bench_$tag" step "$n" "$kind" "$d" 3 --no-start --kernels --tetpass 2>&1 |
                    grep -E "^(tetpass|kernel:|gpuflips|refused)" | sed "s#^#$tag $n $kind $d | #"
            done
        done
    done
    ;;
ncu)
    NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
    HW=gpu__time_duration.sum,launch__registers_per_thread,launch__block_size
    HW+=,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active
    HW+=,smsp__issue_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum
    HW+=,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,lts__t_bytes.sum
    HW+=,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct
    HW+=,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active
    dcgmi profile --pause 2>/dev/null
    for n in ${SIZES:-2097152}; do
        for kind in jittered halo; do
            for d in 0.03 0.1; do
                timeout 280 "$NCU" --target-processes all --clock-control none --nvtx --nvtx-include "s3_update/" \
                    --nvtx-include "s3_cells/" --nvtx-include "tetpass/" --print-nvtx-rename kernel --metrics "$HW" \
                    --csv --page raw "$dir/voronoi_bench_$tag" step "$n" "$kind" "$d" 3 --no-start --nvtx --tetpass \
                    >"$dir/ncu_${tag}_${n}_${kind}_$d.csv" 2>"$dir/ncu_${tag}_${n}_${kind}_$d.err"
                echo "ncu $n $kind $d exit $?"
            done
        done
    done
    dcgmi profile --resume 2>/dev/null
    ;;
esac
kill $clock
awk -F, '{print $2}' "$dir/clock-$SLURM_JOB_ID.csv" | sort | uniq -c
