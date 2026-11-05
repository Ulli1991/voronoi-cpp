#!/bin/bash
# Experiment 2: symptoms on Sod and the pure Mach 1.75 shock, by Courant number and N.
L=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa/scripts/diag/ladder.sh
Ns="4096 16384 65536"
$L sta sod "$Ns" --
$L mov08 sod "$Ns" -- --moving
$L mov04 sod "$Ns" -- --moving --courant=0.4
$L mov04u sod "$Ns" -- --moving --courant=0.4 --unfused
$L mov015 sod "$Ns" -- --moving --courant=0.15
$L aro sod "$Ns" -- --moving --dt=arepo
$L sta shock "$Ns" --
$L mov08 shock "$Ns" -- --moving
$L mov04 shock "$Ns" -- --moving --courant=0.4
$L mov015 shock "$Ns" -- --moving --courant=0.15
