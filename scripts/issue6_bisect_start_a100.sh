#!/bin/bash
# Bisect of the 256³ exact start (issue #6) on one A100 (gpudev): `voronoi_bench step 16777216 jittered 0.03 1 --kernels`
# (start_ms, the median of three starts in one run, and every start kernel's time), each candidate alternating with the
# reference, ROUNDS rounds (default 4). Binaries: <bin dir>/voronoi_bench_<commit>.
#   sbatch -p gpudev -o <log>/%x-%j.out scripts/issue6_bisect_start_a100.sh <bin dir> <reference> <candidate>...
#SBATCH -J gd6_bisect
#SBATCH -p gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0
dir="$1"
ref="$2"
shift 2
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.applications.graphics --format=csv,noheader
for cand in "$@"; do
    for r in $(seq "${ROUNDS:-4}"); do
        for c in "$ref" "$cand"; do
            echo "-- $c round $r (pair $ref $cand)"
            timeout 200 "$dir/voronoi_bench_$c" step 16777216 jittered 0.03 1 --kernels 2>&1 | grep -E "^start|start_kernel"
        done
    done
done
nvidia-smi --query-gpu=clocks.sm,clocks.applications.graphics --format=csv,noheader
