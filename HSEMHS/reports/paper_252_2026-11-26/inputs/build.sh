#!/bin/bash
# build.sh: the five inputs of IO/tau252 rebuilt with the current builders, for comparison with the inputs of the paper runs
source ~/loadgcc.sh >/dev/null 2>&1
J=/tmp/julia-1.12.3/bin/julia; D=out/inputs_rebuild_2026-11-26
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
M3=/mn/stornext/d9/data/harshm/bifrost_data/en024048_hion/385; SRC=../IO/BIFROST_en024048_hion_0_504_0_504.nc
b() { n=$1; shift; $J --startup-file=no --project=. -t 48 scripts/inputs/make_tau_input.jl $M3 $SRC $D/input_$n.nc $D/truth_$n.h5 "$@" > $D/build_$n.log 2>&1; echo "$n EXIT $?"; }
b eos_mu1.0 mu=1 tau=eos
b m3d_mu1.0 mu=1 tau=multi3d
b eos_mu0.707_az0 mu=0.707 azimuth_deg=0 tau=eos
b eos_mu0.5_az0 mu=0.5 azimuth_deg=0 tau=eos
/tmp/hsemhs_venv/bin/python scripts/inputs/make_logm_input.py --src $SRC --out $D/input_logm_mu1.0.nc --truth $D/truth_logm_mu1.0.h5 --multi3d $M3 > $D/build_logm_mu1.0.log 2>&1; echo "logm EXIT $?"
echo ALLDONE
