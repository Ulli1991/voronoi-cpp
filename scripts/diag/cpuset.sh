#!/bin/bash
# The matrix on a CPU node, one process per config, one thread each: cpuset.sh <set> ...
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
export CB=/raven/u/uli/voronoi-cpp/build-1ddiag/ompbin OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs_mc NMAX=${NMAX:-16384}
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
unset OMP_PLACES
for s in "$@"; do
  for c in off static z02 z05 z10 z33 n05 cw33 cw10 tp tpz05 aro arotp aroz05 arotpz05 c04 c04z05 c04tp; do
    ONLY=$c bash $D/matrix.sh $s &
  done
done
wait
