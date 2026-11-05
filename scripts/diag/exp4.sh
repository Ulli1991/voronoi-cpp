#!/bin/bash
# Pure shock against N, Sod at the same N.
D=$(dirname $0); L=$D/ladder.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
$L c0.8 shock "16384" -- --moving
~/jax-env/bin/python $D/where.py shock $R/c0.8_shock_16384.npy
$L c0.8 sod "16384" -- --moving
~/jax-env/bin/python $D/where.py sod $R/c0.8_sod_16384.npy
~/jax-env/bin/python $D/prof.py sod $R/c0.8_sod_16384.npy 0.72 0.94 22
