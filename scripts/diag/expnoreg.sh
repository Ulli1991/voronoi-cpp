#!/bin/bash
# 3D: does the one-pass loss need the regulariser? Vortex and uniform state, regularisation off, one- and two-pass; cuda3.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
export BIN3=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda3/hydro_wave3d OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs9
for m in "--moving --no-regularise" "--moving --no-regularise --two-pass"; do
  echo "== vortex $m"; bash $D/exp3d.sh vortex "32 64 128" --limiter=none --jitter=0.1 $m
  echo "== uniform jitter .25 $m"; bash $D/exp3d.sh sound "32 64 128" --amp=0 --jitter=0.25 $m
  echo "== sound jitter .25 $m"; bash $D/exp3d.sh sound "32 64 128" --amp=1e-4 --jitter=0.25 $m
done
echo "== vortex nx 256 no reg"; bash $D/exp3d.sh vortex "256" --limiter=none --jitter=0.1 --moving --no-regularise
