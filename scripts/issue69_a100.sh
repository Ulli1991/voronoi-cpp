#!/bin/bash
# Issue #69 (one quantising pass instead of two) in one gpu1 job against main: builds of main (ref), the branch (new)
# and the branch with the gate scripts/issue69_snap_check.inc compiled into Mesh<3>::update (check); ctest of the check
# build on the A100 (every update of every test compares its points with the former second pass), every step against
# a fresh exact build on seven inputs, checksums of ref and new, step rates at 128³ and 256³ alternating, and ncu bytes
# of the quantising kernels. From the branch:
#   sbatch -o <log dir>/%x-%j.out scripts/issue69_a100.sh <ref source tree> <build root> [ctest]
# (ctest: only the check build and its ctest)
#SBATCH -J i69
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=01:45:00
set -uo pipefail
ref_src=$(realpath "$1")
here=$(pwd)
bin="$2/job-$SLURM_JOB_ID"
mkdir -p "$bin/check-src"
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
echo "== ref $(cat "$ref_src/REF" 2>/dev/null), new $(git log --oneline -1 | cut -c1-60)$(git diff --quiet HEAD -- src || echo ' +changes')"
# The check tree: the branch's sources with the gate included after move_screened.
cp -r "$here/CMakeLists.txt" "$here/src" "$here/bench" "$bin/check-src/"
mesh="$bin/check-src/src/voronoi_construct/voronoi_mesh.hpp"
cp "$here/scripts/issue69_snap_check.inc" "$bin/check-src/src/voronoi_construct/"
sed -i 's|^#include <string>$|#include <string>\n#include <cstdio>\n#include <cstdlib>|' "$mesh"
sed -i 's|^\( *\)tet_repair::move_screened(exec_, positions_, box_, tets_, state_, snapped);$|&\n#include "issue69_snap_check.inc"|' "$mesh"
grep -c issue69_snap_check "$mesh"
sides=(ref new check)
[[ "${3:-}" == ctest ]] && sides=(check)
for side in "${sides[@]}"; do
    src=$here
    [[ $side == ref ]] && src=$ref_src
    [[ $side == check ]] && src=$bin/check-src
    cmake -S "$src" -B "$bin/build-$side" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
        -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper -DCMAKE_CXX_EXTENSIONS=OFF >"$bin/$side.configure.log" 2>&1
done
if [[ "${3:-}" != ctest ]]; then
    cmake --build "$bin/build-ref" --target voronoi_bench --parallel 4 >"$bin/ref.build.log" 2>&1 &
    cmake --build "$bin/build-new" --target voronoi_bench --parallel 4 >"$bin/new.build.log" 2>&1 &
fi
cmake --build "$bin/build-check" --parallel 10 >"$bin/check.build.log" 2>&1
wait
grep -E " error|error:" "$bin"/*.build.log | head
for side in "${sides[@]}"; do cp "$bin/build-$side/voronoi_bench" "$bin/voronoi_bench_$side"; done
export SNAP69_LOG="$bin/snap69.log"
gate() {  # the gate's counts over all processes so far
    awk '{split($2,u,"=");split($3,p,"=");U+=u[2];P+=p[2];n++} END {print "snap69 processes=" n " updates=" U " points=" P}' "$SNAP69_LOG"
}
echo "== ctest (check: new + the gate)"
ctest --test-dir "$bin/build-check" --output-on-failure 2>&1 | tail -40
gate
[[ "${3:-}" == ctest ]] && exit 0
run() {  # run <tag> <args...>: one bench run, its lines prefixed
    local tag="$1"
    shift
    timeout 600 "$bin/voronoi_bench_$tag" "$@" --no-start 2>&1 |
        grep -E "^(gpuflips|geometry_checksum|verify|refused|mesh)" | sed "s#^#$tag $* | #"
}
echo "== verify (check): every step against a fresh exact build"
for kind in jittered uniform clustered halo lattice wave cosmicweb; do
    for d in 0.03 0.1 0.3; do run check step 262144 "$kind" "$d" 4 --verify; done
done
for d in 0.03 0.1 0.3; do run check step 2097152 jittered "$d" 3 --verify; done
echo "== gate counts"
gate
grep -vc "differ=0" "$SNAP69_LOG"
echo "== bits"
for kind in jittered uniform clustered halo lattice wave cosmicweb; do
    for d in 0.03 0.1 0.3; do
        for tag in ref new; do run "$tag" step 2097152 "$kind" "$d" 5 --checksum; done
    done
done
echo "== rates"
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu --format=csv,noheader -l 5 >"$bin/clock.csv" &
clock=$!
for n in 2097152 16777216; do
    for d in 0.03 0.1 0.3; do
        for rep in 1 2 3; do
            for tag in ref new; do run "$tag" step "$n" jittered "$d" 10; done
        done
    done
done
kill $clock
sort -t, -k2 "$bin/clock.csv" | awk -F, '{print $2}' | sort | uniq -c
echo "== ncu: the quantising kernels and the screen (128³, jittered, 0.1, steps 2 and 3)"
NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
HW=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread
dcgmi profile --pause 2>/dev/null
for tag in ref new; do
    timeout 600 "$NCU" --target-processes all --clock-control none --print-kernel-base demangled \
        --kernel-name-base demangled --kernel-name "regex:(snap|screen)" --metrics "$HW" --csv --page raw \
        "$bin/voronoi_bench_$tag" step 2097152 jittered 0.1 3 --no-start >"$bin/ncu_$tag.csv" 2>"$bin/ncu_$tag.err"
    echo "ncu $tag exit $?"
done
dcgmi profile --resume 2>/dev/null
nvidia-smi --query-gpu=clocks.sm,clocks.applications.graphics --format=csv,noheader
