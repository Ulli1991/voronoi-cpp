#!/bin/bash
# The README's rates after a change, against the commit before it, alternating on one A100 (short jobs, one mode each):
#   sbatch -o <log dir>/%x-%j.out scripts/readme_rates_a100.sh <ref build dir> <new build dir> <mode>
# Each build dir holds voronoi_bench and library_bench. SIZES="2097152" or "16777216" picks one size (default both).
# rebuild: plain warp rebuild with faces (voronoi_bench rebuild n kind r), jittered, white noise, halo; 5 timed builds
#          at 128³, 3 at 256³, two rounds
# start:   the exact start (voronoi_bench step n jittered 0.1 1: start_ms, median of 3 inside), two rounds; at 128³ also
#          the moving step at 0.03 / 0.1 / 0.3 spacings (six steps)
# volumes: volumes and centroids only, device to device (library_bench build --path=warp-vo), jittered, 6 repeats
#SBATCH -J rates
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
ref=$(realpath "$1")
new=$(realpath "$2")
mode="$3"
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
scratch="${TMPDIR:-/tmp}/rates-$SLURM_JOB_ID"
mkdir -p "$scratch"
nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader -l 5 >"$scratch/clock.csv" &
clock=$!
bench() {  # bench <tag> <args...>: one voronoi_bench run, its lines prefixed
    local tag="$1" dir="$ref"
    shift
    [[ $tag == new ]] && dir="$new"
    timeout 600 "$dir/voronoi_bench" "$@" 2>&1 | grep -E "^(warp|clip_checksum|start:|gpuflips|unclosed)" |
        sed "s#^#$tag $* | #"
}
case "$mode" in
rebuild)
    for n in ${SIZES:-2097152 16777216}; do
        r=5
        [[ $n -gt 2097152 ]] && r=3
        for kind in jittered uniform halo; do
            for round in 1 2; do
                for tag in ref new; do bench "$tag" rebuild "$n" "$kind" "$r" --no-check; done
            done
        done
    done
    ;;
start)
    for n in ${SIZES:-2097152 16777216}; do
        for round in 1 2; do
            for tag in ref new; do bench "$tag" step "$n" jittered 0.1 1; done
        done
        [[ $n -gt 2097152 ]] && continue
        for d in 0.03 0.1 0.3; do
            for tag in ref new; do bench "$tag" step "$n" jittered "$d" 6 --no-start; done
        done
    done
    ;;
volumes)
    for n in ${SIZES:-2097152 16777216}; do
        pts="$scratch/points_$n.bin"
        "$ref/library_bench" points "$n" jittered "$pts" >/dev/null
        for round in 1 2; do
            for tag in ref new; do
                dir="$ref"
                [[ $tag == new ]] && dir="$new"
                "$dir/library_bench" build "$pts" --path=warp-vo --repeats=6 2>&1 | grep -iE "ms|cells" | head -4 |
                    sed "s#^#$tag volumes $n | #"
            done
        done
    done
    ;;
esac
kill $clock
awk -F, '{print $2}' "$scratch/clock.csv" | sort | uniq -c
