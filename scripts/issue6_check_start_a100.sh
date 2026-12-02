#!/bin/bash
# Two questions of issue #6 on one A100 (gpudev), each binary a CUDA build of the named commit:
# (1) is the failing cell check of uniform input (faces=2*owned:NO, sweep jobs 33199949 and 33200215) deterministic:
#     `voronoi_bench rebuild <n> uniform 3` (points of support::make_points, seed 20261029, in slot order), 3 times at
#     64³ and 256³, and the same at 128³ (which passed);
# (2) is the 256³ exact start slower on <new> than on <old>: `voronoi_bench step 16777216 jittered 0.03 1 --kernels`,
#     alternating, 3 rounds; then 128³ once each for scale.
#   sbatch -p gpudev -o <log>/%x-%j.out scripts/issue6_check_start_a100.sh <new voronoi_bench> <old voronoi_bench>
#SBATCH -J gd6_check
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
new="$1"
old="$2"
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu --format=csv,noheader -l 2 >"clock-gd6check-$SLURM_JOB_ID.csv" &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
echo "== (1) cell checks, new"
for n in 262144 2097152 16777216; do
    for r in 1 2 3; do
        echo "-- rebuild $n uniform 3, round $r"
        timeout 300 "$new" rebuild "$n" uniform 3 2>&1 | grep -E "certified=|warp:|clip_checksum"
    done
done
echo "== (2) exact start at 256³, alternating"
for r in 1 2 3; do
    for side in old new; do
        bin=$new
        [[ $side == old ]] && bin=$old
        echo "-- $side round $r"
        timeout 300 "$bin" step 16777216 jittered 0.03 1 --kernels 2>&1 | grep -E "^start|start_kernel" | head -40
    done
done
for side in old new; do
    bin=$new
    [[ $side == old ]] && bin=$old
    echo "-- $side 128³"
    timeout 120 "$bin" step 2097152 jittered 0.03 1 2>&1 | grep -E "^start"
done
