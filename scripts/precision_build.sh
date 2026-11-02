#!/bin/bash
# Precision study: precision_build.sh <src> <builddir> [targets...] [-- extra cmake args]
# A CUDA build with at most -j4 (Raven login node rule; JOBS overrides inside a job).
set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
src="$1"; dir="$2"; shift 2
targets=()
extra=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--" ]]; then shift; extra=("$@"); break; fi
    targets+=(--target "$1"); shift
done
if [[ ! -f "$dir/CMakeCache.txt" ]]; then
    cmake -S "$src" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
        -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper "${extra[@]}" > "$dir.cmake.log" 2>&1 || { tail -20 "$dir.cmake.log"; exit 1; }
fi
cmake --build "$dir" -j"${JOBS:-4}" "${targets[@]}" > "$dir.build.log" 2>&1 || { grep -E "error" -A3 "$dir.build.log" | head -60; exit 1; }
grep -E "Built target" "$dir.build.log" || true
