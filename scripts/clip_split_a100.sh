#!/bin/bash
# Split and batched-round clipping (shell_voronoi_rounds.hpp) against main on one A100:
#   sbatch --export=ALL,DESIGNS="main rounds:32+b1+apart",KINDS=uniform -o jobs/%x-%j.out scripts/clip_split_a100.sh <mode> [args]
# Binaries in jobs/: voronoi_bench_main (origin/main) and voronoi_bench_$NEW (this branch; VORONOI_CLIP picks the design).
#SBATCH -J clip_split
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --export=ALL
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
bin=jobs
new="${NEW:-new}"
mode="$1"
shift
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu --format=csv,noheader -l 5 >"$bin/clock-$SLURM_JOB_ID.csv" &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
# A design: ref (origin/main's binary), main (main's kernel in this binary), split or rounds:<take>, optionally
# +b<0|1|2> (2R only, R8 box, P1 balls; default 2), +apart (finish kernel apart) and @<tag> (binary jobs/voronoi_bench_<tag>).
run() {
    local design="$1" tag="$new" apart=0
    shift
    [[ "$design" == *@* ]] && tag="${design#*@}" && design="${design%@*}"
    local balls=2
    [[ "$design" =~ \+b([0-2]) ]] && balls="${BASH_REMATCH[1]}" && design="${design/+b$balls/}"
    [[ "$design" == *+apart ]] && apart=1 && design="${design%+apart}"
    export VORONOI_CLIP_BALLS=$balls
    case "$design" in
    ref) ${NCU_PREFIX:-} $bin/voronoi_bench_main "$@" ;;
    main) VORONOI_CLIP=main ${NCU_PREFIX:-} $bin/voronoi_bench_$tag "$@" ;;
    split) VORONOI_CLIP=split VORONOI_CLIP_APART=$apart ${NCU_PREFIX:-} $bin/voronoi_bench_$tag "$@" ;;
    rounds:*) VORONOI_CLIP=rounds VORONOI_CLIP_APART=$apart VORONOI_CLIP_TAKE="${design#rounds:}" ${NCU_PREFIX:-} $bin/voronoi_bench_$tag "$@" ;;
    esac
}
designs="${DESIGNS:-ref main split rounds:32}"
kinds="${KINDS:-jittered uniform clustered halo lattice wave}"
case "$mode" in
rate)  # rate <n> <rounds>: construct_ms of every design, interleaved
    for r in $(seq "$2"); do
        for kind in $kinds; do
            for d in $designs; do
                echo "== rate $d $kind $1 round $r"
                run "$d" rebuild "$1" "$kind" 5 --no-check | grep -E "^warp"
            done
        done
    done
    ;;
stats)  # stats <n>: reads, clips, cuts and rounds per cell of the round designs, with the cell check
    for kind in $kinds; do
        for d in $designs; do
            [ "$d" = ref ] && continue
            echo "== stats $d $kind $1"
            VORONOI_CLIP_STATS=1 run "$d" rebuild "$1" "$kind" 1 | grep -E "^(warp|rounds|check|status|cells|#)" | grep -v shuffle
        done
    done
    ;;
checksum)  # checksum <n>: cells_checksum after the build and geometry checksums of two steps
    for kind in $kinds; do
        for d in $designs; do
            echo "== checksum $d $kind $1"
            run "$d" step "$1" "$kind" 0.1 2 --checksum | grep -E "^(start|mesh|geometry_checksum)"
        done
    done
    ;;
start)  # start <n>: the exact start (clipping with rings and tet_start), designs with @meas (-DVORONOI_MEASURE)
    for kind in $kinds; do
        for d in $designs; do
            echo "== start $d $kind $1"
            run "$d" step "$1" "$kind" 0.1 0 | grep -E "^start"
        done
    done
    ;;
dump)  # dump <n>: each particle's neighbour set and geometry after the build (scripts compare designs)
    mkdir -p "$bin/dump"
    for kind in $kinds; do
        for d in $designs; do
            echo "== dump $d $kind $1"
            run "$d" step "$1" "$kind" 0.1 0 --dump-cells="$bin/dump/${d//[:+@]/_}_$kind" | grep -E "^mesh"
        done
    done
    ;;
ncu)  # ncu <n>: registers, local loads, stalls and DRAM bytes of the clipping kernels
    NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
    HW=gpu__time_duration.sum,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active
    HW+=,smsp__inst_executed.sum,dram__bytes_read.sum,dram__bytes_write.sum
    HW+=,sm__sass_inst_executed_op_local_ld.sum,sm__sass_inst_executed_op_local_st.sum
    for st in long_scoreboard short_scoreboard no_instruction wait barrier membar math_pipe_throttle mio_throttle lg_throttle; do
        HW+=",smsp__warp_issue_stalled_${st}_per_warp_active.pct"
    done
    dcgmi profile --pause 2>/dev/null
    for kind in $kinds; do
        for d in $designs; do
            echo "== ncu $d $kind $1"
            NCU_PREFIX="timeout 600 $NCU --target-processes all --clock-control none --kernel-name-base demangled --kernel-name regex:warp::Kernel|rounds::|construct_pass --metrics $HW --csv --page raw" \
                run "$d" rebuild "$1" "$kind" 1 --no-check >"$bin/ncu_${d//[:+@]/_}_$kind-$SLURM_JOB_ID.csv" 2>&1
            echo "ncu exit $?"
        done
    done
    dcgmi profile --resume 2>/dev/null
    ;;
esac
