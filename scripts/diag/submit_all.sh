#!/bin/bash
# Submit the matrix and the 3D experiments on one A100 each.
L=/raven/u/uli/voronoi-cpp/build-1ddiag/logs
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
for s in ${MATRIX-sod wc so smooth weak speed}; do
  sbatch --export=ALL -o $L/m-$s-%j.out $D/gpu.sh bash $D/matrix.sh $s
done
for s in ${THREED-sound smooth tube sedov bits}; do
  sbatch --export=ALL -o $L/t-$s-%j.out $D/gpu.sh bash $D/exp3d2.sh $s
done
