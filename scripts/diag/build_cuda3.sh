#!/bin/bash
# CUDA build of hydro_wave3d alone, login node, in its own directory (jobs run from cuda2).
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
R=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa
B=/raven/u/uli/voronoi-cpp/build-1ddiag
cmake -S $R -B $B/cuda3 -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper | tail -1
make -C $B/cuda3 -j4 hydro_wave3d 2>&1 | grep -E "error|Built target hydro" | cut -c1-220
