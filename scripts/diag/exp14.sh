#!/bin/bash
# Prototype: flatten width and threshold over Mach; ring and frozen entropy.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
B=/raven/u/uli/voronoi-cpp/build-1ddiag
R=$B/runs
source /etc/profile.d/modules.sh
module purge
module load gcc/15
g++ -O2 -std=c++17 $D/lagr.cpp -o $B/lagr || exit 1
N=${N:-4096}
for m in 1.3 1.6556 2 3; do
for args in "0 0" "0.05 0" "0.1 0" "0.05 1" "0.1 1" "0.02 1"; do
  set -- $args
  steps=$($B/lagr $N $m 0.8 0 $R/l.npy $1 $2)
  echo "M=$m flatten=$1 wide=$2 $(~/jax-env/bin/python $D/ring.py shock $R/l.npy $steps --mach=$m) | L1 $(~/jax-env/bin/python $D/../diag_1d.py shock $R/l.npy --mach=$m | sed 's/Linf.*//')"
done
done
