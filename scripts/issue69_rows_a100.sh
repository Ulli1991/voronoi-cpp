#!/bin/bash
# Issue #69, second part: the branch's head (whole rows written by the quantising pass) against main (ref) and the one
# pass alone (v1), binaries of a first scripts/issue69_a100.sh job in <dir>. Step rates at 128³ and 256³ alternating,
# checksums of ref and the head, and ncu bytes of the quantising kernels. From the branch:
#   sbatch -o <log dir>/%x-%j.out scripts/issue69_rows_a100.sh <dir with voronoi_bench_ref, voronoi_bench_new> <build root>
#SBATCH -J i69rows
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=01:15:00
set -uo pipefail
first=$(realpath "$1")
bin="$2/rows-$SLURM_JOB_ID"
mkdir -p "$bin"
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
echo "== v2 $(git log --oneline -1 | cut -c1-60)$(git diff --quiet HEAD -- src || echo ' +changes')"
cmake -S . -B "$bin/build-v2" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
    -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper -DCMAKE_CXX_EXTENSIONS=OFF >"$bin/configure.log" 2>&1
cmake --build "$bin/build-v2" --target voronoi_bench --parallel 16 >"$bin/build.log" 2>&1
grep -E " error|error:" "$bin/build.log" | head
cp "$first/voronoi_bench_ref" "$bin/voronoi_bench_ref"
cp "$first/voronoi_bench_new" "$bin/voronoi_bench_v1"
cp "$bin/build-v2/voronoi_bench" "$bin/voronoi_bench_v2"
run() {  # run <tag> <args...>: one bench run, its lines prefixed
    local tag="$1"
    shift
    timeout 600 "$bin/voronoi_bench_$tag" "$@" --no-start 2>&1 |
        grep -E "^(gpuflips|geometry_checksum|refused)" | sed "s#^#$tag $* | #"
}
echo "== bits"
for kind in jittered uniform clustered halo lattice wave cosmicweb; do
    for d in 0.03 0.1 0.3; do
        for tag in ref v2; do run "$tag" step 2097152 "$kind" "$d" 5 --checksum; done
    done
done
echo "== rates"
nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader -l 5 >"$bin/clock.csv" &
clock=$!
for n in 2097152 16777216; do
    for d in 0.03 0.1 0.3; do
        for rep in 1 2 3; do
            for tag in ref v1 v2; do run "$tag" step "$n" jittered "$d" 10; done
        done
    done
done
kill $clock
awk -F, '{print $2}' "$bin/clock.csv" | sort | uniq -c
echo "== ncu"
NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
HW=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread
dcgmi profile --pause 2>/dev/null
for tag in ref v2; do
    timeout 600 "$NCU" --target-processes all --clock-control none --print-kernel-base demangled \
        --kernel-name-base demangled --kernel-name "regex:(snap|screen)" --metrics "$HW" --csv --page raw \
        "$bin/voronoi_bench_$tag" step 2097152 jittered 0.1 3 --no-start >"$bin/ncu_$tag.csv" 2>"$bin/ncu_$tag.err"
    echo "ncu $tag exit $?"
done
dcgmi profile --resume 2>/dev/null
nvidia-smi --query-gpu=clocks.sm,clocks.applications.graphics --format=csv,noheader
