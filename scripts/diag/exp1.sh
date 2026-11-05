#!/bin/bash
# Experiment 1: order on the exact nonlinear simple wave.
L=$(dirname $0)/ladder.sh
Ns="64 128 256 512 1024 2048 4096"
$L static simple "$Ns" --amp=0.1 -- --amp=0.1
$L moving simple "$Ns" --amp=0.1 -- --amp=0.1 --moving
$L static-nolim simple "$Ns" --amp=0.1 -- --amp=0.1 --limiter=none
$L moving-nolim simple "$Ns" --amp=0.1 -- --amp=0.1 --moving --limiter=none
$L moving-noreg simple "$Ns" --amp=0.1 -- --amp=0.1 --moving --no-regularise
