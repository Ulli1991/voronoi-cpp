#!/bin/bash
# ladder.sh <tag> <problem> "<N list>" <analysis flags> -- <hydro_1d flags>
R=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa
B=${BIN:-/raven/u/uli/voronoi-cpp/build-1ddiag/omp/hydro_1d}
O=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OMP_PROC_BIND=${OMP_PROC_BIND:-false}
tag=$1; p=$2; ns=$3; shift 3
ana=(); while [[ $# -gt 0 && "$1" != "--" ]]; do ana+=("$1"); shift; done; shift
for n in $ns; do
  f=$O/${tag}_${p}_$n.npy
  line=$($B $p $n --repeats=1 --out=$f "$@" 2>&1 | grep '^ours')
  steps=$(sed 's/.* steps=\([0-9]*\).*/\1/' <<<"$line"); sorts=$(sed 's/.*sorts=\([0-9]*\).*/\1/' <<<"$line")
  res=$(PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1 /u/uli/jax-env/bin/python $R/scripts/diag_1d.py $p $f "${ana[@]}" 2>&1 | tail -1)
  echo "$tag $p N=$n steps=$steps sorts=$sorts  $res"
done
