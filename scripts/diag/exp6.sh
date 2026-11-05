#!/bin/bash
# Pure shock at Sod's Mach number and neighbours: does post-shock ringing depend on M and C?
D=$(dirname $0); L=$D/ladder.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
N=${N:-8192}
for m in 1.3 1.5 1.6556 1.75 2 3; do
  $L m$m shock "$N" --mach=$m -- --moving --mach=$m
  ~/jax-env/bin/python $D/where.py shock $R/m${m}_shock_$N.npy --mach=$m | grep "swept\|near"
done
