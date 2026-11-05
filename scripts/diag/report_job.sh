#!/bin/bash
# The tables of runs_m, one process per problem so that a CPU node does them in parallel: report_job.sh
D=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag
B=/raven/u/uli/voronoi-cpp/build-1ddiag
export PYTHONPATH=/raven/u/uli/LUNA/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
bash $D/report.sh $B/runs_m $B/m_gpu.txt $B/logs/m-sod-*.out $B/logs/m-wc-*.out $B/logs/m-so-*.out $B/logs/m-smooth-*.out $B/logs/m-weak-*.out $B/logs/m-extra-*.out
