#!/bin/bash
# Does the same shock ring on a static mesh? Static run, ring metric.
D=$(dirname $0)
B=${BIN:-/raven/u/uli/voronoi-cpp/build-1ddiag/hydro_1d.v2}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OMP_PROC_BIND=false PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/raven/u/uli/LUNA/src
N=${N:-4096}
for args in "1.6556 0.8" "1.6556 0.6" "1.6556 0.4" "1.75 0.8" "2 0.8" "2 0.6" "3 0.8" "3 0.5"; do
  set -- $args
  f=$R/stat.npy
  steps=$($B shock $N --repeats=1 --mach=$1 --courant=$2 --out=$f 2>/dev/null | grep ^ours | sed 's/.* steps=\([0-9]*\).*/\1/')
  echo "static M=$1 C=$2 $(~/jax-env/bin/python $D/ring.py shock $f $steps --mach=$1)"
done
