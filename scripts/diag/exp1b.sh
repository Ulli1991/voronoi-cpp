#!/bin/bash
# Experiment 1b: sound, entropy with bulk flow, Galilean boost, irregular start mesh.
L=$(dirname $0)/ladder.sh
Ns="64 256 1024 4096"
$L s-sta sound "$Ns" --amp=1e-5 -- --amp=1e-5
$L s-mov sound "$Ns" --amp=1e-5 -- --amp=1e-5 --moving
$L e-sta entropy "$Ns" --amp=0.2 --boost=1 -- --amp=0.2 --boost=1
$L e-mov entropy "$Ns" --amp=0.2 --boost=1 -- --amp=0.2 --boost=1 --moving
$L boost3-mov simple "$Ns" --amp=0.1 --boost=3.3 -- --amp=0.1 --boost=3.3 --moving
$L boost3-sta simple "$Ns" --amp=0.1 --boost=3.3 -- --amp=0.1 --boost=3.3
$L jit0.5-mov simple "$Ns" --amp=0.1 -- --amp=0.1 --moving --jitter=0.5
$L jit0.5-sta simple "$Ns" --amp=0.1 -- --amp=0.1 --jitter=0.5
$L jit0.5-mov-noreg simple "$Ns" --amp=0.1 -- --amp=0.1 --moving --jitter=0.5 --no-regularise
$L jit0.5-mov-nolim simple "$Ns" --amp=0.1 -- --amp=0.1 --moving --jitter=0.5 --limiter=none
