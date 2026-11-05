#!/bin/bash
# Sedov table of runs_s by scripts/hydro_sedov_compare.py: final radius, peak density, L1.
R=/raven/u/uli/voronoi-cpp/build-1ddiag/runs_s
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/u/uli/jax-env/bin/python /raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/hydro_sedov_compare.py $R/sedov.png off64=$R/off-64 tp64=$R/tp-64 z02-64=$R/z02-64 z05-64=$R/z05-64 z10-64=$R/z10-64 tpz05-64=$R/tpz05-64 off128=$R/off-128 tp128=$R/tp-128 z02-128=$R/z02-128 z05-128=$R/z05-128 z10-128=$R/z10-128 tpz05-128=$R/tpz05-128 2>&1 | grep -E "final|10000|L1|Error" | cut -c1-200
grep -E "^== |phases_ms" /raven/u/uli/voronoi-cpp/build-1ddiag/logs/t-sedov-*.out | sed 's/phases_ms_median: primitives=[0-9.]* //; s/drift=[0-9.]* //' | cut -c1-140
