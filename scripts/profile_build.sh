#!/bin/bash
# Builds for the profile of 2026-11-18 (research_notes/profile_2026-11-18.md), on a compute node:
#   sbatch -o /raven/u/uli/voronoi-cpp-joblogs/profile-2026-11-18/%x-%j.out scripts/profile_build.sh
# voronoi_bench of voronoi-cpp main (abd3d39) in voronoi-cpp/build-prof, hydro_sedov of luna-cpp main (2d08e1e, pin 6ead543)
# in luna-cpp/build-prof, both Release with -lineinfo (line numbers for Nsight Compute; device code optimised as usual), and
# the Kokkos Tools connector scripts/kp_profile.cpp. Binaries are copied to $OUT so later rebuilds cannot race a job.
#SBATCH -J prof_build
#SBATCH -p interactive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
OUT=/raven/u/uli/voronoi-cpp-joblogs/profile-2026-11-18/bin
mkdir -p "$OUT"
common=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper
        -DKokkos_DIR=/u/uli/kokkos-cuda/lib64/cmake/Kokkos -DCMAKE_CXX_FLAGS=-lineinfo)
g++ -O2 -shared -fPIC -std=c++17 -I"$CUDA_HOME/include" /raven/u/uli/voronoi-cpp-prof/scripts/kp_profile.cpp -o "$OUT/libkp_profile.so" -ldl
cmake -S /raven/u/uli/voronoi-cpp -B /raven/u/uli/voronoi-cpp/build-prof "${common[@]}" >/dev/null
cmake --build /raven/u/uli/voronoi-cpp/build-prof --target voronoi_bench -j 8 2>&1 | tail -3
cp -n /raven/u/uli/voronoi-cpp/build-prof/voronoi_bench "$OUT/"  # -n: a running job may hold the copy
cmake -S /raven/u/uli/luna-cpp -B /raven/u/uli/luna-cpp/build-prof "${common[@]}" >/dev/null
cmake --build /raven/u/uli/luna-cpp/build-prof --target luna_hydro_sedov -j 8 2>&1 | tail -3
cp /raven/u/uli/luna-cpp/build-prof/hydro_sedov "$OUT/"
ls -la "$OUT"
