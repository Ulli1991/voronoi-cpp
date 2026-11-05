#!/bin/bash
# What the timed-out jobs left: expfinish.sh <norm|sound>
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
CB=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda2
export PYTHONDONTWRITEBYTECODE=1
case "$1" in
norm)
  B=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda3/hydro_wave3d
  R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs_n
  for cfg in "tp:--moving --two-pass" "tpnl:--moving --two-pass --limiter=none" "stanl:--limiter=none"; do
    tag=${cfg%%:*}; flags=${cfg#*:}
    for n in 32 64 128 256; do
      f=$R/vortex_${tag}_$n.npy
      [[ -s $f ]] || $B vortex $n --jitter=0.1 --out2=$f $flags 2>&1 | grep -E "rror" | tr '\n' ' '
      s=4; [[ $n -ge 256 ]] && s=2
      echo "vortex $tag nx=$n $(/u/uli/jax-env/bin/python $D/norm3d.py vortex $f $n $s 2>&1 | tail -1)"
    done
  done
  ;;
sound)
  export BIN3=$CB/hydro_wave3d OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs9
  E3="bash $D/exp3d.sh"
  Ns=${NS:-32 64 128 256}
  echo "== sound static jitter 0.1"; $E3 sound "$Ns" --amp=1e-4 --jitter=0.1
  echo "== sound static jitter 0.25"; $E3 sound "$Ns" --amp=1e-4 --jitter=0.25
  echo "== uniform jitter 0.25 moving"; $E3 sound "$Ns" --amp=0 --jitter=0.25 --moving
  echo "== uniform jitter 0.25 moving two-pass"; $E3 sound "$Ns" --amp=0 --jitter=0.25 --moving --two-pass
  echo "== uniform jitter 0.1 moving"; $E3 sound "$Ns" --amp=0 --jitter=0.1 --moving
  ;;
esac
