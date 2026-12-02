#!/bin/bash
# Every A100 number the README quotes, re-measured on the tree it runs from (issue #6), in sections that each fit a
# 15-minute gpudev job (SECTIONS, default all in this order): build (all targets; also on a CPU node), ctest, rebuild (six
# inputs at 128³ and 256³, and its peak memory), start (the exact start of the same), steps (ten steps, steps 2-10, two
# rounds, three spacings), long (500 steps of the bench flow), memory (a step's peak with and without a re-sort), 2d, derivatives
# (geometry_derivative_bench), library (voronoi-cpp's rows of the library benchmark; LIBRARY_SIZES). Node, clock and lines in <out>.
#   SECTIONS="rebuild start" sbatch -p gpudev --time=00:15:00 -o <log dir>/%x-%j.out scripts/readme_numbers_a100.sh <build dir> <library data dir> <out dir>
#SBATCH -J readme_nums
#SBATCH -p gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
build="$1"
data="$2"
out="$3"
mkdir -p "$out" "$data/volumes"
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.current.sm,clocks.applications.graphics,clocks.mem --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu --format=csv,noheader -l 5 >"$out/clock-$SLURM_JOB_ID.csv" &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
echo "== source $(git log --oneline -1 | cut -c1-70)$(git diff --quiet HEAD -- src CMakeLists.txt || echo ' +changes')"
bench="$build/voronoi_bench"
lines="$out/lines-$SLURM_JOB_ID.txt"
run() {  # run <args...>: one voronoi_bench run, its result lines prefixed by the arguments
    timeout 900 "$bench" "$@" 2>&1 | grep -E "^(gpuflips|start|rebuild|warp|mesh|memory|refused|kernel|layout)" |
        sed "s#^#$* | #" | tee -a "$lines"
}
for section in ${SECTIONS:-build ctest rebuild start steps long memory 2d derivatives library}; do
    echo "== $section"
    case "$section" in
    build)
        cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
            -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper -DCMAKE_CXX_EXTENSIONS=OFF >"$out/configure.log" 2>&1
        cmake --build "$build" --parallel "${SLURM_CPUS_PER_TASK:-18}" >"$out/build.log" 2>&1
        echo "build exit $?"
        grep -E " error|error:" "$out/build.log" | head
        ;;
    ctest) ctest --test-dir "$build" --output-on-failure 2>&1 | tail -30 ;;
    rebuild)
        for n in 2097152 16777216; do
            for kind in jittered uniform clustered halo lattice wave; do run rebuild "$n" "$kind" 5 --no-check; done
            run rebuild "$n" jittered 2 --no-check --memory
        done
        ;;
    start)
        for n in 2097152 16777216; do
            for kind in jittered uniform clustered halo lattice wave; do run step "$n" "$kind" 0.03 1; done
        done
        ;;
    steps)
        for n in 2097152 16777216; do
            for d in 0.03 0.1 0.3; do
                for rep in 1 2; do run step "$n" jittered "$d" 10 --no-start; done
            done
        done
        ;;
    long)
        for d in 0.03 0.1 0.3; do run step 2097152 jittered "$d" 500 --no-start; done
        run step 16777216 jittered 0.1 500 --no-start
        ;;
    memory)
        for n in 2097152 16777216; do
            run step "$n" jittered 0.1 6 --no-start --memory
            run step "$n" jittered 0.1 6 --no-start --memory --every=3
        done
        ;;
    2d)
        for n in 1048576 16777216; do
            for kind in jittered random clustered lattice; do
                timeout 600 "$build/mesh2d_bench" "$kind" "$n" --move=0.03 2>&1 | sed "s#^#2d $kind $n | #" | tee -a "$lines"
            done
        done
        ;;
    derivatives)
        for args in "3 2097152 jittered 7" "3 2097152 uniform 7" "2 1048576 jittered 7"; do
            "$build/geometry_derivative_bench" $args 2>&1 | grep "^geomderiv:" | tee -a "$lines"
        done
        ;;
    library)
        export LIBBENCH_COMMIT="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src bench || echo +local)"
        lib="$out/voronoi-cpp-a100-$SLURM_JOB_ID.jsonl"
        for n in ${LIBRARY_SIZES:-2097152 16777216}; do
            for kind in jittered uniform clustered halo bluenoise; do
                for path in warp warp-host warp-host-vc warp-vo warp-host-vo exact; do
                    "$build/library_bench" build "$data/points/${kind}_${n}.pts" --path=$path --repeats=3 \
                        --volumes="$data/volumes/voronoi-cpp-${path}-a100_${kind}_${n}.f64" >>"$lib" 2>>"$out/library.err"
                done
            done
        done
        if [[ " ${LIBRARY_SIZES:-2097152} " == *" 2097152 "* ]]; then  # the moving trajectories are at 128³
            for kind in jittered cosmicweb surface; do
                "$build/library_bench" step "$data/points/${kind}_2097152_step0.03.trj" \
                    --volumes="$data/volumes/voronoi-cpp-step-a100_${kind}_2097152_step10.f64" >>"$lib" 2>>"$out/library.err"
            done
        fi
        echo "library records: $(grep -c . "$lib")"
        ;;
    esac
done
nvidia-smi --query-gpu=clocks.sm,clocks.applications.graphics --format=csv,noheader
