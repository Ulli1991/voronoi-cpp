#!/bin/bash
# Reruns of the numbers from the shared-file period, alone: 3D flatten 0.05 wide, limited, one and two pass.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
export BIN3=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda2/hydro_wave3d OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs9
for m in "--moving --flatten=0.05 --wide" "--moving --two-pass --flatten=0.05 --wide"; do
  echo "== simple $m"; bash $D/exp3d.sh simple "32 64 128" $m
  echo "== vortex $m"; bash $D/exp3d.sh vortex "32 64 128" $m
done
