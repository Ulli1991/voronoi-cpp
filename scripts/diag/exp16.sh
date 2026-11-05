#!/bin/bash
# GCL: uniform state, bulk flow, rough start mesh with the regulariser moving points: must stay uniform to rounding.
# Crossing without regularisation on the wide Shu-Osher.
D=$(dirname $0); L=$D/ladder.sh
B=/raven/u/uli/voronoi-cpp/build-1ddiag/omp/hydro_1d
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
REF=/raven/u/uli/voronoi-cpp/build-1d/runs/refs
export OMP_NUM_THREADS=2 OMP_PROC_BIND=false PYTHONDONTWRITEBYTECODE=1
$L gcl entropy "1024 4096" --amp=0 --boost=1.7 -- --amp=0 --boost=1.7 --moving --jitter=0.98
for n in 1024 4096; do
  $B shu-osher $n --repeats=1 --moving --no-regularise --out=$R/x.npy 2>/dev/null | grep ^ours | sed 's/riemann.*steps/steps/; s/ wall.*//'
  ~/jax-env/bin/python $D/ref_l1.py shu-osher $R/x.npy -5 5 $REF -5 5 2>/dev/null
  $B shu-osher-wide $((2*n)) --repeats=1 --moving --no-regularise --out=$R/x.npy 2>/dev/null | grep ^ours | sed 's/riemann.*steps/steps/; s/ wall.*//'
  ~/jax-env/bin/python $D/ref_l1.py shu-osher $R/x.npy -15 5 $REF -5 5 2>/dev/null
done
