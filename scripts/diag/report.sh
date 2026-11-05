#!/bin/bash
# report.sh <runs dir> <out txt> <logs glob>: matrix.py and tables.py
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1
R=$1; O=$2; shift 2
/u/uli/jax-env/bin/python $D/matrix.py $R "$@" > $O.rows 2>&1
/u/uli/jax-env/bin/python $D/tables.py $R > $O 2>&1
wc -l $O.rows $O
