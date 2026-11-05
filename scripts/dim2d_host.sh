#!/bin/bash
# Host (OpenMP) build of one target, at most 4 jobs (fit for the login node), and with RUN=1 a run:
#   [RUN=1] [LIMIT=<s>] scripts/dim2d_host.sh <target> [args]
set -uo pipefail
. /etc/profile.d/modules.sh
module purge
module load gcc/15 cmake hdf5-serial 2>/dev/null
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
b="${BUILD:-/raven/u/uli/voronoi-cpp/build-2d}/omp"
[[ -f $b/CMakeCache.txt ]] || cmake -S "$repo" -B "$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-gcc15 \
    -DCMAKE_CXX_FLAGS="-march=icelake-server" | tail -2
target="$1"
shift
timeout 540 make -C "$b" -j4 "$target" 2>&1 | grep -E "error|Error |warning:|Built target $target" | head -"${HEAD:-40}"
if [[ "${RUN:-0}" == 1 ]]; then
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OMP_PROC_BIND=false
    time timeout "${LIMIT:-300}" "$b/$target" "$@" 2>&1 | tail -"${TAIL:-60}"
fi
