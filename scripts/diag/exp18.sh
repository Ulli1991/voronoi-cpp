#!/bin/bash
# Prototype: ring and frozen entropy of the pure shock against N, default and wide flatten.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
B=/raven/u/uli/voronoi-cpp/build-1ddiag
R=$B/runs
for n in 1024 4096 16384 65536; do
  for fl in "0 0" "0.05 1"; do
    set -- $fl
    steps=$($B/lagr $n 1.6556 0.8 0 $R/n.npy $1 $2)
    echo "N=$n flatten=$1 wide=$2 $(~/jax-env/bin/python $D/ring.py shock $R/n.npy $steps --mach=1.6556)"
  done
done
