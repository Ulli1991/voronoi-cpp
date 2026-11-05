#!/bin/bash
# 3D order: exp3d.sh <problem> "<nx list>" [bench flags]
D=$(dirname $0)
B=${BIN3:-/raven/u/uli/voronoi-cpp/build-1ddiag/omp/hydro_wave3d}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_PROC_BIND=${OMP_PROC_BIND:-false}
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
p=$1; ns=$2; shift 2
ampa=(); for a in "$@"; do [[ "$a" == --amp=* ]] && ampa+=("$a"); done
for n in $ns; do
  f=$R/w3_${p}_${n}_$$.npy
  line=$($B $p $n --out=$f "$@" 2>&1 | grep -E "^ours3d|rror|terminate" | sed 's/courant=.* steps/steps/; s/M_cell_updates_per_s/Mups/')
  echo "$line  $* L1: $(~/jax-env/bin/python $D/l1_3d.py $p $f "${ampa[@]}" 2>&1 | tail -1)"
  rm -f $f
done
