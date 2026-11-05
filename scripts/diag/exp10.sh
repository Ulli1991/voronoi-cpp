#!/bin/bash
# GPU: Woodward-Colella by x region against the LUNA reference; Shu-Osher wide against narrow by N; 3D order.
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
CB=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda
B=$CB/hydro_1d
W=$CB/hydro_1d_wide
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs9}
REF=/raven/u/uli/voronoi-cpp/build-1d/runs/refs
mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1
py=/u/uli/jax-env/bin/python
wc() {
  bin=$1; tag=$2; n=$3; shift 3
  f=$R/wc_${tag}_$n.npy
  line=$($bin woodward-colella $n --repeats=1 --out=$f "$@" | grep ^ours | sed 's/.* steps=/steps=/; s/ t=[0-9.]* / /; s/ cell_updates.*//')
  echo "WC $tag N=$n $line"
  $py $D/ref_l1.py woodward-colella $f 0 1 $REF 0 1 0 0.6 0.6 0.7 0.7 0.75 0.75 0.8 0.8 0.87 0.87 1 2>/dev/null | sed 's/^/   /'
}
so() {
  bin=$1; tag=$2; n=$3; shift 3
  f=$R/so_${tag}_$n.npy
  $bin shu-osher-wide $((2 * n)) --repeats=1 --out=$f "$@" | grep ^ours | sed 's/.* steps=/steps=/; s/ t=[0-9.]* / /; s/ cell_updates.*//; s/^/SOwide '$tag' N='$n' /'
  $py $D/ref_l1.py shu-osher $f -15 5 $REF -5 5 -5 0 0 5 2>/dev/null | sed 's/^/   /'
}
if [[ "$1" == wc ]]; then
  for n in ${WCN:-4096 16384 65536 131072}; do
    wc $B c08 $n --moving
    wc $W c08fw05 $n --moving --flatten=0.05 --wide
    wc $B aro $n --moving --dt=arepo
    [[ $n -le 16384 ]] && wc $B noreg $n --moving --no-regularise
  done
fi
if [[ "$1" == so ]]; then
  for n in ${SON:-4096 16384 65536 262144}; do
    so $B mov $n --moving
    so $W movfw05 $n --moving --flatten=0.05 --wide
    so $B sta $n
  done
fi
if [[ "$1" == 3d ]]; then
  export BIN3=$CB/hydro_wave3d OUT=$R
  bash $D/exp3d.sh simple "32 64 128 256" --moving
  bash $D/exp3d.sh simple "32 64 128 256"
  bash $D/exp3d.sh vortex "32 64 128" --moving
  bash $D/exp3d.sh vortex "32 64 128"
  bash $D/exp3d.sh tube "64 128 256" --moving
  bash $D/exp3d.sh tube "64 128 256"
fi
