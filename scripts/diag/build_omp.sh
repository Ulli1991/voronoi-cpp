#!/bin/bash
# Configure and build the OpenMP programs of the diagnosis: build_omp.sh <target>...
R=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa
B=/raven/u/uli/voronoi-cpp/build-1ddiag
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cmake
cmake -S $R -B $B/omp -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-gcc15 -DCMAKE_CXX_FLAGS=-march=icelake-server | tail -1
make -C $B/omp -j4 "$@" 2>&1 | grep -E "error|Error|Built target hydro" | cut -c1-240 | head -20
