#!/bin/bash
# Free-face prototype: Voronoi-style w, exactly Lagrangian w, on the ringing shock; same metric.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
B=/raven/u/uli/voronoi-cpp/build-1ddiag
R=$B/runs
source /etc/profile.d/modules.sh
module purge
module load gcc/15
g++ -O2 -std=c++17 $D/lagr.cpp -o $B/lagr || exit 1
N=${N:-4096}
for args in "1.6556 0.8 0" "1.6556 0.8 1" "1.6556 0.8 2" "1.6556 0.8 0 0" "1.75 0.8 0" "1.75 0.8 1" "2 0.8 0" "2 0.8 1" "1.6556 0.4 0" "1.6556 0.4 1"; do
  set -- $args
  steps=$($B/lagr $N $1 $2 $3 $R/l.npy ${4:-0})
  echo "M=$1 C=$2 mode=$3 flatten=${4:-0} $(~/jax-env/bin/python $D/ring.py shock $R/l.npy $steps --mach=$1)"
done
steps=$($B/lagr $N 1.6556 0.8 0 $R/l.npy 0.05); echo "mode 0 flatten .05 $(~/jax-env/bin/python $D/ring.py shock $R/l.npy $steps --mach=1.6556)"
steps=$($B/lagr $N 1.6556 0.8 1 $R/l.npy 0.05); echo "mode 1 flatten .05 $(~/jax-env/bin/python $D/ring.py shock $R/l.npy $steps --mach=1.6556)"
