#!/bin/bash
# Cheaper clipping arithmetic (branch clip-arith) against main on one A100:
#   sbatch --export=ALL,DESIGNS="ref new",KINDS=uniform -o jobs/%x-%j.out scripts/clip_arith_a100.sh <mode> [args]
# Binaries in jobs/: voronoi_bench_ref (main) and voronoi_bench_<tag> built at e2966b1, whose VORONOI_CLIP_VARIANT picks
# the prototype; a design is <tag>[:variant].
#SBATCH -J clip_arith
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
mode="$1"
shift
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu --format=csv,noheader -l 5 >"$bin/clock-$SLURM_JOB_ID.csv" &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
run() {
    local design="$1" variant=""
    shift
    [[ "$design" == *:* ]] && variant="${design#*:}" && design="${design%%:*}"
    VORONOI_CLIP_VARIANT="$variant" ${PREFIX:-} $bin/voronoi_bench_$design "$@"
}
designs="${DESIGNS:-ref new}"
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
start)  # start <n> <rounds>: the exact start (start_ms), interleaved
    for r in $(seq "$2"); do
        for kind in $kinds; do
            for d in $designs; do
                echo "== start $d $kind $1 round $r"
                run "$d" step "$1" "$kind" 0.1 0 | grep -E "^start"
            done
        done
    done
    ;;
checksum)  # checksum <n>: checksums after the build and two steps, and the rebuild's cell check
    for kind in $kinds; do
        for d in $designs; do
            echo "== checksum $d $kind $1"
            run "$d" step "$1" "$kind" 0.1 2 --checksum | grep -E "^(start|mesh|geometry_checksum)"
            run "$d" rebuild "$1" "$kind" 1 | grep -E "^(check|status|cells)"
        done
    done
    ;;
measure)  # measure <n> <every>: counters of the measurement build (designs as tags of -DVORONOI_MEASURE binaries)
    for kind in $kinds; do
        for d in $designs; do
            echo "== measure $d $kind $1"
            run "$d" rebuild "$1" "$kind" 1 --no-check --measure="$2" | grep -vE "shuffle"
        done
    done
    ;;
ncu)  # ncu <n> [set]: the warp kernel, with source counters for the -lineinfo binaries
    NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
    dcgmi profile --pause 2>/dev/null
    for kind in $kinds; do
        for d in $designs; do
            echo "== ncu $d $kind $1"
            PREFIX="timeout 800 $NCU --target-processes all --clock-control none --kernel-name-base demangled --kernel-name regex:warp::Kernel --launch-count 1 --section ${2:-SourceCounters} --section SpeedOfLight --section LaunchStats --section WarpStateStats --import-source yes -f -o $bin/ncu_${d//[:]/_}_$kind-$SLURM_JOB_ID" \
                run "$d" rebuild "$1" "$kind" 1 --no-check >/dev/null 2>&1
            echo "ncu exit $?"
        done
    done
    dcgmi profile --resume 2>/dev/null
    ;;
esac
