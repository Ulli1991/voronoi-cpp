#!/bin/bash
# 3D: order and the switches. exp3d2.sh sound|smooth|tube|sedov|bits
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
CB=/raven/u/uli/voronoi-cpp/build-1ddiag/cuda2
export BIN3=$CB/hydro_wave3d OUT=/raven/u/uli/voronoi-cpp/build-1ddiag/runs9
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs_s
mkdir -p $R
E3="bash $D/exp3d.sh"
case "$1" in
sound)
  Ns=${NS:-32 64 128 256}
  for j in 0.1 0.25 0; do for m in "--moving" "--moving --two-pass"; do
    echo "== sound jitter=$j $m"; $E3 sound "$Ns" --amp=1e-4 --jitter=$j $m
  done; done
  echo "== sound static jitter 0.1"; $E3 sound "$Ns" --amp=1e-4 --jitter=0.1
  echo "== sound static two-pass jitter 0.1"; $E3 sound "$Ns" --amp=1e-4 --jitter=0.1 --two-pass
  echo "== uniform"; $E3 sound "$Ns" --amp=0 --jitter=0.25 --moving
  echo "== uniform two-pass"; $E3 sound "$Ns" --amp=0 --jitter=0.25 --moving --two-pass
  ;;
smooth)
  for m in "--moving --two-pass" "--moving --flatten=0.05 --wide" "--moving --two-pass --flatten=0.05 --wide" "--moving --limiter=none" "--moving --two-pass --limiter=none"; do
    echo "== simple $m"; $E3 simple "32 64 128 256" $m
    echo "== vortex $m"; $E3 vortex "32 64 128 256" $m
  done
  echo "== vortex moving"; $E3 vortex "256" --moving
  echo "== vortex static"; $E3 vortex "256"
  ;;
tube)
  for m in "--moving --two-pass" "--moving --flatten=0.05 --wide" "--moving --flatten=0.1 --wide" "--moving --flatten=0.02 --wide" "--moving --two-pass --flatten=0.05 --wide"; do
    echo "== tube $m"; $E3 tube "64 128 256" $m
  done
  ;;
sedov)
  S=$CB/hydro_sedov
  for side in ${SIDES:-64 128}; do
    while read -r tag flags; do
      echo "== sedov $tag $side"
      mkdir -p $R/$tag-$side
      $S $side jittered --moving $flags --out=$R/$tag-$side --memory 2>&1 | grep -E "^hydro|^run|wall_s|phase|median|rate" | cut -c1-220 | tail -6
    done <<EOF2
off
tp --two-pass
z02 --flatten=0.02 --wide
z05 --flatten=0.05 --wide
z10 --flatten=0.1 --wide
tpz05 --two-pass --flatten=0.05 --wide
EOF2
  done
  ;;
bits)
  # Switch off: the state hash against the base branch build on the same device.
  for b in /raven/u/uli/voronoi-cpp/build-1d/cuda/hydro_sedov $CB/hydro_sedov; do
    $b 32 jittered --moving --snapshots=0 --steps=50 2>&1 | grep -E "^checksum"
  done
  ;;
esac
