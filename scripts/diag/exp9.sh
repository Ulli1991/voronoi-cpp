#!/bin/bash
# GPU: symptoms and switches. Sod, WC, Shu-Osher wide by N; one-line results.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
B=${BIN:-/raven/u/uli/voronoi-cpp/build-1ddiag/cuda/hydro_1d}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs9}
REF=/raven/u/uli/voronoi-cpp/build-1d/runs/refs
mkdir -p $R
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
py=~/jax-env/bin/python
sod() {
  tag=$1; n=$2; shift 2
  f=$R/sod_${tag}_$n.npy
  line=$($B sod $n --repeats=1 --out=$f "$@" | grep ^ours)
  steps=$(sed 's/.* steps=\([0-9]*\).*/\1/' <<<"$line"); wall=$(sed 's/.*wall_s=\([0-9.e+-]*\).*/\1/' <<<"$line"); sorts=$(sed 's/.*sorts=\([0-9]*\).*/\1/' <<<"$line")
  echo "SOD $tag N=$n steps=$steps sorts=$sorts wall=$wall mean-L1 $($py $D/diag_1d.py sod $f | sed 's/Linf.*//')"
  $py $D/ref_sod.py $f
}
if [[ "$1" == sod || -z "$1" ]]; then
for n in 4096 16384 65536 262144; do
  sod c08 $n --moving
  sod c08fl $n --moving --flatten=0.05
  sod c04 $n --moving --courant=0.4
  sod c04fl $n --moving --courant=0.4 --flatten=0.05
  sod static $n
  [[ $n -le 65536 ]] && sod aro $n --moving --dt=arepo
done
fi
