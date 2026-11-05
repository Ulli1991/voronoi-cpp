#!/bin/bash
# The real kernel's wide flatten against the prototype, and default bits unchanged.
D=$(dirname $0)
B=/raven/u/uli/voronoi-cpp/build-1ddiag/omp
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
$B/hydro_1d shock 4096 --repeats=1 --moving 2>/dev/null | grep ^ours | sed 's/.*hash/hash/'
$B/hydro_1d_wide shock 4096 --repeats=1 --moving 2>/dev/null | grep ^ours | sed 's/.*hash/hash/'
steps=$($B/hydro_1d_wide shock 4096 --repeats=1 --moving --mach=1.6556 --flatten=0.05 --wide --out=$R/w.npy 2>/dev/null | grep ^ours | sed 's/.* steps=\([0-9]*\).*/\1/')
~/jax-env/bin/python $D/ring.py shock $R/w.npy $steps --mach=1.6556
