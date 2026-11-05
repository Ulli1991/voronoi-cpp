#!/bin/bash
# Shu-Osher: how much padding on the inflow side does it take? Same h as N = 4096 on length 10, L1 rho v P on [-5, 5].
D=$(dirname $0)
B=/raven/u/uli/voronoi-cpp/build-1ddiag/omp/hydro_1d
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
REF=/raven/u/uli/voronoi-cpp/build-1d/runs/refs
export OMP_NUM_THREADS=2 OMP_PROC_BIND=false PYTHONDONTWRITEBYTECODE=1
for p in 0 1 2 3 4 5; do
  n=$(( (10 + p) * 4096 / 10 ))
  $B shu-osher $n --repeats=1 --moving --pad=$p --out=$R/p.npy 2>/dev/null | grep ^ours | sed 's/ mesh.* steps/ steps/; s/ wall.*//'
  echo "pad $p: $(~/jax-env/bin/python $D/ref_l1.py shu-osher $R/p.npy $((-5-p)) 5 $REF -5 5 2>/dev/null)"
done
