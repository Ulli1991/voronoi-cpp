#!/bin/bash
# One switch at a time on the ringing pure shock (M = 1.6556, Sod's Mach, Courant 0.8) and Sod.
D=$(dirname $0)
B=${BIN:-/raven/u/uli/voronoi-cpp/build-1ddiag/omp/hydro_1d}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs}
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_PROC_BIND=${OMP_PROC_BIND:-false}
N=${N:-4096}
run() {
  m=$1; c=$2; shift 2
  f=$R/e8.npy
  steps=$($B shock $N --repeats=1 --moving --mach=$m --courant=$c --out=$f "$@" 2>/dev/null | grep ^ours | sed 's/.* steps=\([0-9]*\).*/\1/')
  echo "M=$m C=$c $* $(~/jax-env/bin/python $D/ring.py shock $f $steps --mach=$m)  | L1 $(~/jax-env/bin/python $D/diag_1d.py shock $f --mach=$m)"
}
run 1.6556 0.8
run 1.6556 0.8 --mesh-half
run 1.6556 0.8 --flatten=0.1
run 1.6556 0.8 --flatten=0.05
run 1.6556 0.8 --flatten=0.2
run 1.6556 0.4 --flatten=0.1
run 2 0.8 --flatten=0.1
run 3 0.8 --flatten=0.1
L=$D/ladder.sh
$L fl0.1 simple "64 256 1024 4096" --amp=0.1 -- --amp=0.1 --moving --flatten=0.1
