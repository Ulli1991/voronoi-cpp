#!/bin/bash
# Sod region table of the CPU runs that exist.
D=$(dirname $0); R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
for f in mov08_sod_4096 mov08_sod_16384 sta_sod_4096 sta_sod_16384 sta_sod_65536; do
  echo $f; ~/jax-env/bin/python $D/ref_sod.py $R/$f.npy 2>/dev/null
done
time /raven/u/uli/voronoi-cpp/build-1ddiag/lagr 4096 1.6556 0.8 0 $R/l.npy 0
