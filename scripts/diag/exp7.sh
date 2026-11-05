#!/bin/bash
# Ringing of the pure shock over (Mach, Courant): N = 16384 unless set. On GPU.
D=$(dirname $0)
B=${BIN:-/raven/u/uli/voronoi-cpp/build-1ddiag/cuda/hydro_1d}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs}
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
N=${N:-16384}
run() {
  m=$1; c=$2; shift 2
  f=$R/scan_${m}_${c}.npy
  steps=$($B shock $N --repeats=1 --moving --mach=$m --courant=$c --out=$f "$@" | grep ^ours | sed 's/.* steps=\([0-9]*\).*/\1/')
  echo "M=$m C=$c $* $(~/jax-env/bin/python $D/ring.py shock $f $steps --mach=$m)"
}
for c in 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.15; do run 1.6556 $c; done
for m in 1.2 1.3 1.4 1.5 1.55 1.6 1.6556 1.7 1.75 1.8 1.85 1.9 2 2.5 3 5; do run $m 0.8; done
run 1.6556 0.8 --riemann=hll
run 1.6556 0.8 --unfused
run 1.6556 0.8 --no-regularise
run 1.6556 0.8 --limiter=cell
run 1.6556 0.8 --order=0
