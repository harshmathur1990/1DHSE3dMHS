#!/bin/bash
# gen1.sh TAG MU AZ [KEY=VALUE ...]: scripts/viewing/make_mhs_control.jl → input_TAG.nc, truth_TAG.h5 (16 threads)
source ~/loadgcc.sh >/dev/null 2>&1
J=/tmp/julia-1.12.3/bin/julia; C=out/control_2026-11-26
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
TAG=$1; MU=$2; AZ=$3; shift 3
$J --startup-file=no --project=. -t 16 scripts/viewing/make_mhs_control.jl $MU $AZ $C/input_$TAG.nc $C/truth_$TAG.h5 "$@" > $C/gen_$TAG.log 2>&1
echo "gen $TAG EXIT $?"
