#!/bin/bash
# Two-pass smoke: default bits, 1D smooth order, ringing shock, N small. OpenMP.
D=$(dirname $0); L=$D/ladder.sh
B=/raven/u/uli/voronoi-cpp/build-1ddiag/omp/hydro_1d
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
export OMP_NUM_THREADS=2 OMP_PROC_BIND=false PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
$B shock 4096 --repeats=1 --moving 2>/dev/null | grep ^ours | sed 's/.*hash/hash/'
Ns="64 256 1024"
$L tp simple "$Ns" --amp=0.1 -- --amp=0.1 --moving --two-pass
$L tpj simple "$Ns" --amp=0.1 -- --amp=0.1 --moving --two-pass --jitter=0.5
$L tps simple "$Ns" --amp=0.1 -- --amp=0.1 --two-pass
$L tpg entropy "1024" --amp=0 --boost=1.7 -- --amp=0 --boost=1.7 --moving --jitter=0.98 --two-pass
for c in 0.8 0.4; do
  steps=$($B shock 4096 --repeats=1 --moving --mach=1.6556 --courant=$c --two-pass --out=$R/tp.npy 2>/dev/null | grep ^ours | sed 's/.* steps=\([0-9]*\).*/\1/')
  echo "two-pass shock C=$c $(~/jax-env/bin/python $D/ring.py shock $R/tp.npy $steps --mach=1.6556)"
done
