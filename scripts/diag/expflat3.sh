#!/bin/bash
# 3D flattening at high thresholds: order on smooth flow, tube, Sedov.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
CB=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda2
export BIN3=$CB/hydro_wave3d OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs9
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs_s
E3="bash $D/exp3d.sh"
for z in 0.33 1; do for w in "--wide" ""; do
  m="--moving --flatten=$z $w"
  echo "== simple $m"; $E3 simple "32 64 128" $m
  echo "== vortex $m"; $E3 vortex "32 64 128" $m
  echo "== tube $m"; $E3 tube "64 128 256" $m
done; done
for side in 64 128; do
  for z in 0.33 1; do
    tag=z$z-$side; mkdir -p $R/$tag
    echo "== sedov $tag"; $CB/hydro_sedov $side jittered --moving --flatten=$z --wide --out=$R/$tag 2>&1 | grep -E "^phases_ms" | cut -c1-200
  done
done
