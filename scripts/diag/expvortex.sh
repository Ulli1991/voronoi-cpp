#!/bin/bash
# 3D Yee vortex, limiter off, L1 L2 Linf: expvortex.sh <one|two>: one-pass or two-pass; each: moving, static, jitter 0.1, lattice.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
CB=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda2
export BIN3=$CB/hydro_wave3d OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs9
Ns=${NS:-32 64 128 256}
tp=""
[[ "$1" == two ]] && tp="--two-pass"
for j in 0.1 1e-5; do
  for m in "--moving" ""; do
    echo "== vortex limiter none jitter=$j $m $tp"
    bash $D/exp3d.sh vortex "$Ns" --limiter=none --jitter=$j $m $tp
  done
done
