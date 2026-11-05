#!/bin/bash
# GPU: Sod by N, one thing at a time; region table and frozen entropy (ref_sod.py).
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
CB=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda
B=$CB/hydro_1d
W=$CB/hydro_1d_wide
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs9}
mkdir -p $R
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
py=/u/uli/jax-env/bin/python
sod() {
  bin=$1; tag=$2; n=$3; shift 3
  f=$R/sod_${tag}_$n.npy
  line=$($bin sod $n --repeats=1 --out=$f "$@" | grep ^ours)
  steps=$(sed 's/.* steps=\([0-9]*\).*/\1/' <<<"$line"); wall=$(sed 's/.*wall_s=\([0-9.e+-]*\).*/\1/' <<<"$line"); sorts=$(sed 's/.*sorts=\([0-9]*\).*/\1/' <<<"$line")
  echo "SOD $tag N=$n steps=$steps sorts=$sorts wall=$wall"
  $py $D/ref_sod.py $f 2>/dev/null
}
for n in ${NS:-4096 16384 65536 262144}; do
  sod $B static $n
  sod $B c08 $n --moving
  sod $W c08fw05 $n --moving --flatten=0.05 --wide
  sod $W c08fw02 $n --moving --flatten=0.02 --wide
  sod $W c04fw05 $n --moving --courant=0.4 --flatten=0.05 --wide
  sod $B c04 $n --moving --courant=0.4
  sod $B c06 $n --moving --courant=0.6
  sod $B c015 $n --moving --courant=0.15
  sod $B sta063 $n --courant=0.63
  [[ $n -le 65536 ]] && sod $B aro $n --moving --dt=arepo
  sod $B c08hll $n --moving --riemann=hll
done
