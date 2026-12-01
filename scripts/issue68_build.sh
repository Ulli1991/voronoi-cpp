#!/bin/bash
# Issue #68: CUDA builds on a CPU node, so the A100 jobs (scripts/issue68_a100.sh) only run. One build per spec:
#   sbatch -o <log dir>/%x-%j.out scripts/issue68_build.sh <out dir> '<tag>|<source tree>[|<flags>[|<target>]]' ...
# into <out dir>/build-<tag>, with extra compile flags (e.g. -DVORONOI_NO_SPLIT_FIND) and one target (default: all,
# bench and tests); voronoi_bench is copied to <out dir>/voronoi_bench_<tag>.
#SBATCH -J i68build
#SBATCH -p interactive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
set -uo pipefail
out="$1"
shift
mkdir -p "$out"
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
for spec in "$@"; do
    IFS='|' read -r tag src flags target <<<"$spec"
    src=$(realpath "$src")
    echo "== $tag: $src $(git -C "$src" log --oneline -1 2>/dev/null | cut -c1-60)$(cat "$src/REF" 2>/dev/null) flags='${flags:-}'"
    cmake -S "$src" -B "$out/build-$tag" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
        -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper -DCMAKE_CXX_EXTENSIONS=OFF \
        -DCMAKE_CXX_FLAGS="${flags:-}" >"$out/$tag.configure.log" 2>&1
    cmake --build "$out/build-$tag" ${target:+--target "$target"} --parallel 8 >"$out/$tag.build.log" 2>&1
    echo "build $tag exit $?"
    grep -E " error|error:" "$out/$tag.build.log" | head
    cp "$out/build-$tag/voronoi_bench" "$out/voronoi_bench_$tag"
done
