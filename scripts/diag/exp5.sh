#!/bin/bash
# Shu-Osher: the same h on [-5, 5] and on [-15, 5]; moving and static; L1 on [-5,5], [-5,0], [0,5] against LUNA 2^21.
D=$(dirname $0)
B=${BIN:-/raven/u/uli/voronoi-cpp/build-1ddiag/omp/hydro_1d}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs}
REF=/raven/u/uli/voronoi-cpp/build-1d/runs/refs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_PROC_BIND=${OMP_PROC_BIND:-false}
export PYTHONDONTWRITEBYTECODE=1
for n in ${NS:-1024 4096 16384}; do
  for extra in "--moving" ""; do
    tag=so${extra}
    $B shu-osher $n --repeats=1 $extra --out=$R/$tag-narrow-$n.npy | grep ^ours | sed 's/ wall.*//'
    ~/jax-env/bin/python $D/ref_l1.py shu-osher $R/$tag-narrow-$n.npy -5 5 $REF -5 5 -5 0 0 5
    $B shu-osher-wide $((2*n)) --repeats=1 $extra --out=$R/$tag-wide-$n.npy | grep ^ours | sed 's/ wall.*//'
    ~/jax-env/bin/python $D/ref_l1.py shu-osher $R/$tag-wide-$n.npy -15 5 $REF -5 5 -5 0 0 5
  done
done
