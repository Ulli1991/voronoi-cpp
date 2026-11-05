#!/bin/bash
# Sedov at the high thresholds against off.
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs_s
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/u/uli/jax-env/bin/python /raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/hydro_sedov_compare.py $R/sedov2.png off128=$R/off-128 z033-64=$R/z0.33-64 z1-64=$R/z1-64 z033-128=$R/z0.33-128 z1-128=$R/z1-128 2>&1 | grep -E "final|Error" | cut -c1-175
