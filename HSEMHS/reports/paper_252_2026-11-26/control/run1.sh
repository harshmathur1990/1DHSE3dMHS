#!/bin/bash
# run1.sh NAME TAG MU AZ GEOM [KEY=VALUE ...]: measure_steps.jl on input_TAG.nc (1 rank, 16 threads) → NAME/, then measure_analyse.py
# (@T in a value stands for this directory's truth_TAG.h5)
source ~/loadgcc.sh >/dev/null 2>&1
J=/tmp/julia-1.12.3/bin/julia; C=out/control_2026-11-26
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
NAME=$1; TAG=$2; MU=$3; AZ=$4; GEOM=$5; shift 5
T=$PWD/$C/truth_$TAG.h5; A=(); for a in "$@"; do A+=("${a//@T/$T}"); done
O=$C/$NAME; mkdir -p $O
echo "host $(hostname) commit $(git rev-parse --short HEAD) start $(date -Is)" > $O/run.log
/usr/bin/time -f "WALL %e s" $J --startup-file=no --project=. -t 16 scripts/viewing/measure_steps.jl $C/input_$TAG.nc $O $MU $AZ $GEOM "${A[@]}" >> $O/run.log 2>&1
echo "EXIT $?" >> $O/run.log
/tmp/hsemhs_venv/bin/python scripts/viewing/measure_analyse.py $O $C/truth_$TAG.h5 $C/input_$TAG.nc $NAME > $O/steps.txt 2>&1
echo "run $NAME $(tail -1 $O/run.log)"
