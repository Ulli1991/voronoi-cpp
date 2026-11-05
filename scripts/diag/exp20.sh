#!/bin/bash
# 3D moving sound wave against N: jitter 0.1 and lattice, moving and static, and a uniform state.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
export OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs9 BIN3=${BIN3:-/raven/u/uli/voronoi-cpp/build-1ddiag/hydro_wave3d.v0}
mkdir -p $OUT
Ns=${NS:-32 64 128 256}
A=1e-4
for j in 0.1 0.25; do
  echo "== jitter $j moving"; bash $D/exp3d.sh sound "$Ns" --amp=$A --moving --jitter=$j
  echo "== jitter $j static"; bash $D/exp3d.sh sound "$Ns" --amp=$A --jitter=$j
done
echo "== lattice moving"; bash $D/exp3d.sh sound "$Ns" --amp=$A --moving --jitter=0
echo "== uniform state moving jitter 0.25"; bash $D/exp3d.sh sound "$Ns" --amp=0 --moving --jitter=0.25
echo "== jitter .1 moving, limiter none"; bash $D/exp3d.sh sound "$Ns" --amp=$A --moving --jitter=0.1 --limiter=none
