#!/bin/bash
# CUDA build on the login node, -j4.
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
R=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa
B=/raven/u/uli/voronoi-cpp/build-1ddiag
cmake -S $R -B $B/cuda -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper | tail -1
make -C $B/cuda -j4 hydro_1d hydro_1d_wide hydro_wave3d 2>&1 | grep -E "error|Built target hydro"
