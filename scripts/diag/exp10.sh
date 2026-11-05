#!/bin/bash
# Woodward-Colella: L1 by x region against the LUNA reference; switches. Shu-Osher wide against narrow by N.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
B=${BIN:-/raven/u/uli/voronoi-cpp/build-1ddiag/cuda/hydro_1d}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs9}
REF=/raven/u/uli/voronoi-cpp/build-1d/runs/refs
mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1
py=~/jax-env/bin/python
wc() {
  tag=$1; n=$2; shift 2
  f=$R/wc_${tag}_$n.npy
  line=$($B woodward-colella $n --repeats=1 --out=$f "$@" | grep ^ours | sed 's/.* steps=/steps=/; s/ t=.*sorts/ sorts/; s/cell_updates.*//')
  echo "WC $tag N=$n $line"
  $py $D/ref_l1.py woodward-colella $f 0 1 $REF 0 1 0 0.6 0.6 0.7 0.7 0.75 0.75 0.8 0.8 0.87 0.87 1 2>/dev/null | sed 's/^/   /'
}
so() {
  tag=$1; n=$2; shift 2
  f=$R/so_${tag}_$n.npy
  $B shu-osher-wide $((2 * n)) --repeats=1 --out=$f "$@" | grep ^ours | sed 's/.* steps=/steps=/; s/ t=.*sorts/ sorts/; s/ cell_updates.*//; s/^/SOwide '$tag' N='$n' /'
  $py $D/ref_l1.py shu-osher $f -15 5 $REF -5 5 -5 0 0 5 2>/dev/null | sed 's/^/   /'
}
for n in ${WCN:-4096 16384 65536 131072}; do
  wc c08 $n --moving
  wc c08fl $n --moving --flatten=0.05
  wc aro $n --moving --dt=arepo
  [[ $n -le 16384 ]] && wc noreg $n --moving --no-regularise
done
for n in ${SON:-4096 16384 65536 262144}; do
  so mov $n --moving
  so movfl $n --moving --flatten=0.05
  so sta $n
done
