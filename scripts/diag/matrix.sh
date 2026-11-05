#!/bin/bash
# The switch matrix. matrix.sh <set>: runs configs over problems and N, one line per run in the log; files in runs_m.
#   Tables come from matrix.py on the files afterwards.
CB=${CB:-/raven/u/uli/voronoi-cpp/build-1ddiag/cuda2}
R=${OUT:-/raven/u/uli/voronoi-cpp/build-1ddiag/runs_m}
mkdir -p $R
declare -A CFG=(
  [off]="hydro_1d --moving"
  [static]="hydro_1d"
  [z02]="hydro_1d_wide --moving --flatten=0.02 --wide"
  [z05]="hydro_1d_wide --moving --flatten=0.05 --wide"
  [z10]="hydro_1d_wide --moving --flatten=0.1 --wide"
  [z33]="hydro_1d_wide --moving --flatten=0.33 --wide"
  [z100]="hydro_1d_wide --moving --flatten=1 --wide"
  [n05]="hydro_1d --moving --flatten=0.05"
  [cw33]="hydro_1d_cw --moving --cw"
  [cw10]="hydro_1d_cw --moving --cw --flatten=0.1"
  [tp]="hydro_1d --moving --two-pass"
  [tpz05]="hydro_1d_wide --moving --two-pass --flatten=0.05 --wide"
  [aro]="hydro_1d --moving --dt=arepo"
  [arotp]="hydro_1d --moving --dt=arepo --two-pass"
  [aroz05]="hydro_1d_wide --moving --dt=arepo --flatten=0.05 --wide"
  [arotpz05]="hydro_1d_wide --moving --dt=arepo --two-pass --flatten=0.05 --wide"
  [c04]="hydro_1d --moving --courant=0.4"
  [c04z05]="hydro_1d_wide --moving --courant=0.4 --flatten=0.05 --wide"
  [c04tp]="hydro_1d --moving --courant=0.4 --two-pass"
)
one() {  # one <config> <problem> <N> [extra] ; tag from problem and extra given as TAG
  local c=$1 p=$2 n=$3
  [[ -n "$ONLY" && "$c" != "$ONLY" ]] && return
  [[ $n -gt $NMAX ]] && return
  shift 3
  local set=(${CFG[$c]})
  local bin=${set[0]}
  local f=$R/${c}_${TAG:-$p}_$n.npy
  [[ -s $f ]] && return
  line=$($CB/$bin $p $n --repeats=1 --out=$f "${set[@]:1}" "$@" 2>&1 | grep -E "^ours|rror|terminate" | sed 's/.* steps=/steps=/; s/ t=[0-9.e+-]* / /; s/ cell_updates.*M_cell_updates_per_s/ Mups/; s/ hash.*//')
  echo "$c ${TAG:-$p} N=$n $line"
}
ALL="off static z02 z05 z10 z33 n05 cw33 cw10 tp tpz05"
NMAX=${NMAX:-9999999}
SLOWER="aro arotp aroz05 arotpz05 c04 c04z05 c04tp"
[[ -n "$ONLY" ]] && ALL="$ONLY" SLOWER=""
case "$1" in
smooth)
  for n in 64 128 256 512 1024 2048 4096; do
    for c in $ALL $SLOWER; do
      TAG=simple one $c simple $n --amp=0.1
      TAG=simplej one $c simple $n --amp=0.1 --jitter=0.5
      TAG=steep one $c simple $n --amp=0.1 --t-end=0.25
    done
  done
  ;;
sod)
  for n in 256 1024 4096 16384 65536; do
    for c in $ALL $SLOWER; do one $c sod $n; done
  done
  for c in off static z02 z05 z10 cw33 tp tpz05; do one $c sod 262144; done
  ;;
wc)
  for n in 256 1024 4096 16384 65536; do
    for c in $ALL $SLOWER; do one $c woodward-colella $n; done
  done
  for c in off z05 tp tpz05; do one $c woodward-colella 262144; done
  ;;
so)
  for n in 256 1024 4096 16384 65536; do
    for c in $ALL c04 c04z05; do one $c shu-osher-wide $((2 * n)); done
  done
  ;;
weak)
  for m in 1.1 1.3; do
    for n in 256 1024 4096 16384; do
      for c in off static z02 z05 z10 z33 cw33 tp tpz05; do TAG=shock$m one $c shock $n --mach=$m; done
    done
  done
  ;;
extra)
  for c in off z05 z33 cw33 tp tpz05 z100; do one $c woodward-colella 131072; done
  for c in z33 z100; do one $c sod 262144; done
  for n in 256 1024 4096 16384 65536; do one z100 sod $n; one z100 woodward-colella $n; one z100 shu-osher-wide $((2 * n)); done
  one z33 shu-osher-wide 524288; one z100 shu-osher-wide 524288; one off shu-osher-wide 524288; one z05 shu-osher-wide 524288
  for n in 64 128 256 512 1024; do TAG=simple one z100 simple $n --amp=0.1; TAG=simplej one z100 simple $n --amp=0.1 --jitter=0.5; TAG=steep one z100 simple $n --amp=0.1 --t-end=0.25; done
  for m in 1.1 1.3; do for n in 256 1024 4096 16384; do TAG=shock$m one z100 shock $n --mach=$m; done; done
  ;;
speed)
  # throughput, one job: whole step, M cell updates/s, Sod at 2^20, 2000 steps; ringing-free switch costs.
  for n in 4096 65536 1048576; do
    for c in off z05 n05 cw33 tp tpz05; do
      set=(${CFG[$c]})
      for k in 1 2; do
        echo "speed $c N=$n $($CB/${set[0]} sod $n --repeats=2 --steps=2000 "${set[@]:1}" | grep ^ours | sed 's/.* steps=/steps=/; s/ t=.*M_cell_updates_per_s/ Mups/; s/ hash.*//')"
      done
    done
    set=(hydro_1d_wide --moving); echo "speed r3-off N=$n $($CB/${set[0]} sod $n --repeats=2 --steps=2000 "${set[@]:1}" | grep ^ours | sed 's/.* steps=/steps=/; s/ t=.*M_cell_updates_per_s/ Mups/; s/ hash.*//')"
  done
  ;;
esac
