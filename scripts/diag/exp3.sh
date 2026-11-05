#!/bin/bash
# Pure Mach 1.75 shock, small N: does it ring? by Courant number.
D=$(dirname $0); L=$D/ladder.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
for c in 0.8 0.4 0.15; do $L c$c shock "1024 4096" -- --moving --courant=$c; done
$L sta shock "1024 4096" --
for c in 0.8 0.4; do ~/jax-env/bin/python $D/where.py shock $R/c${c}_shock_4096.npy; done
~/jax-env/bin/python - <<EOF
import numpy as np
d=np.load('$R/c0.8_shock_4096.npy')
i=np.argmax(d[:,3]<1.5); print(i, d[i,0])
EOF
