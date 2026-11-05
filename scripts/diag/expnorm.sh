#!/bin/bash
# The 3D end states under every measure: expnorm.sh <vortex|simple>
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
B=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda3/hydro_wave3d
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs_n
mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1
p=$1
for cfg in "mov:--moving" "movnl:--moving --limiter=none" "sta:" "stanl:--limiter=none" "tp:--moving --two-pass" "tpnl:--moving --two-pass --limiter=none"; do
  tag=${cfg%%:*}; flags=${cfg#*:}
  for n in ${NS:-32 64 128 256}; do
    f=$R/${p}_${tag}_$n.npy
    [[ -s $f ]] || $B $p $n --jitter=0.1 --out2=$f $flags 2>&1 | grep -E "rror|^ours3d" | sed 's/.*steps=/steps=/; s/ t=.*wall/ wall/; s/M_cell.*//' | tr '\n' ' '
    s=4; [[ $n -ge 256 ]] && s=2
    echo "$p $tag nx=$n $(/u/uli/jax-env/bin/python $D/norm3d.py $p $f $n $s 2>&1 | tail -1)"
  done
done
