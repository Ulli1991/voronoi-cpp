#!/bin/bash
# The profile of 2026-11-18 (research_notes/profile_2026-11-18.md) on one A100, kernels named by the Kokkos Tools connector
# scripts/kp_profile.cpp (NVTX range per Kokkos label, no extra fences; allocation log):
#   sbatch -o /raven/u/uli/voronoi-cpp-joblogs/profile-2026-11-18/%x-%j.out scripts/profile_a100.sh <mode> [args]
# modes:
#   vor_nsys                  voronoi_bench: 128³ jittered, 6 steps at 0.1 spacings, and the rebuild; nsys + allocation logs
#   vor_ncu <step|rebuild>    Nsight Compute on step 3 (update and update_cells) or on one rebuild (cell list + clipping)
#   luna_nsys <side> <static|moving> [steps]   hydro_sedov jittered; nsys + allocation log, and a --memory run
#   luna_ncu <side> <static|moving> <k> [steps]   Nsight Compute on step k (from one hydro::sweep launch to the next)
#SBATCH -J prof
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial nsight_systems/2026
D=/raven/u/uli/voronoi-cpp-joblogs/profile-2026-11-18
BIN=$D/bin
mode="$1"
shift
job="${SLURM_JOB_ID:-0}"
NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
hostname
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.applications.graphics,clocks.mem --format=csv,noheader
# The connector, built here (a few seconds), so every job has the current one.
g++ -O2 -shared -fPIC -std=c++17 -I"$CUDA_HOME/include" /raven/u/uli/voronoi-cpp-prof/scripts/kp_profile.cpp -o "$BIN/libkp_profile-$job.so" -ldl
export KOKKOS_TOOLS_LIBS=$BIN/libkp_profile-$job.so
nsys_run() {  # nsys_run <tag> <command...>: timeline, summaries, sqlite
    local tag="$1"
    shift
    KP_NVTX=1 KP_LOG="$D/kp_$tag-$job.log" nsys profile -t cuda,nvtx --cuda-memory-usage=true -o "$D/nsys_$tag-$job" -f true "$@" \
        >"$D/out_$tag-$job.txt" 2>&1
    echo "nsys $tag exit $?"
    nsys stats -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,nvtx_sum -f csv -o "$D/nsys_$tag-$job" \
        "$D/nsys_$tag-$job.nsys-rep" >/dev/null 2>&1
    nsys export -t sqlite -o "$D/nsys_$tag-$job.sqlite" -f true "$D/nsys_$tag-$job.nsys-rep" >/dev/null 2>&1
}
M=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
M+=,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,lts__t_bytes.sum
M+=,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__sass_thread_inst_executed_op_dfma_pred_on.sum
M+=,sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum
M+=,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,launch__registers_per_thread
M+=,launch__occupancy_limit_registers,launch__block_size,launch__grid_size,smsp__thread_inst_executed_per_inst_executed.ratio
M+=,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,smsp__inst_executed.sum
M+=,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__cycles_elapsed.avg.per_second
for st in long_scoreboard short_scoreboard math_pipe_throttle lg_throttle mio_throttle tex_throttle branch_resolving \
    no_instruction barrier wait not_selected selected dispatch_stall drain misc membar imc_miss; do
    M+=",smsp__warp_issue_stalled_${st}_per_warp_active.pct"
done
ncu_common=(--target-processes all --clock-control none --nvtx --print-nvtx-rename kernel --kernel-name-base demangled
            --metrics "$M" --csv --page raw)
case "$mode" in
vor_nsys)
    nsys_run vstep "$BIN/voronoi_bench" step 2097152 jittered 0.1 6 --no-start --nvtx=phases
    nsys_run vrebuild "$BIN/voronoi_bench" rebuild 2097152 jittered 3 --no-check --nvtx=phases
    # The bench's own memory phases (Kokkos callbacks replace the connector's, so no connector here) and cudaMemGetInfo.
    KOKKOS_TOOLS_LIBS= "$BIN/voronoi_bench" step 2097152 jittered 0.1 6 --no-start --memory >"$D/mem_vstep-$job.txt" 2>&1
    KOKKOS_TOOLS_LIBS= "$BIN/voronoi_bench" rebuild 2097152 jittered 3 --no-check --memory >"$D/mem_vrebuild-$job.txt" 2>&1
    ;;
vor_ncu)
    dcgmi profile --pause 2>/dev/null
    if [[ "$1" == step ]]; then
        KP_NVTX=1 timeout 820 "$NCU" "${ncu_common[@]}" --nvtx-include "s3_update/" --nvtx-include "s3_cells/" \
            "$BIN/voronoi_bench" step 2097152 jittered 0.1 3 --no-start --nvtx=phases >"$D/ncu_vstep-$job.csv" 2>"$D/ncu_vstep-$job.err"
    else
        KP_NVTX=1 timeout 820 "$NCU" "${ncu_common[@]}" --nvtx-include "list/" --nvtx-include "clip/" \
            "$BIN/voronoi_bench" rebuild 2097152 jittered 1 --no-check --nvtx=phases >"$D/ncu_vrebuild-$job.csv" 2>"$D/ncu_vrebuild-$job.err"
    fi
    echo "ncu exit $?"
    dcgmi profile --resume 2>/dev/null
    ;;
luna_nsys)
    side="$1" motion="$2" steps="${3:-20}"
    mv=()
    [[ "$motion" == moving ]] && mv=(--moving)
    nsys_run "luna_${motion}_$side" "$BIN/hydro_sedov" "$side" jittered "${mv[@]}" --steps="$steps"
    KOKKOS_TOOLS_LIBS= "$BIN/hydro_sedov" "$side" jittered "${mv[@]}" --steps="$steps" --memory >"$D/mem_luna_${motion}_$side-$job.txt" 2>&1
    ;;
luna_ncu)
    side="$1" motion="$2" pick="$3" steps="${4:-14}"
    mv=()
    [[ "$motion" == moving ]] && mv=(--moving)
    dcgmi profile --pause 2>/dev/null
    KP_NVTX=1 KP_STEP=hydro::sweep timeout 820 "$NCU" "${ncu_common[@]}" --nvtx-include "kp_step_$pick" \
        "$BIN/hydro_sedov" "$side" jittered "${mv[@]}" --steps="$steps" >"$D/ncu_luna_${motion}_$side-$job.csv" 2>"$D/ncu_luna_${motion}_$side-$job.err"
    echo "ncu exit $?"
    dcgmi profile --resume 2>/dev/null
    ;;
analyse)  # the table scripts on files already written: analyse <what> <args...> as in profile_analyse.sh
    bash /raven/u/uli/voronoi-cpp-prof/scripts/profile_analyse.sh "$@"
    ;;
esac
