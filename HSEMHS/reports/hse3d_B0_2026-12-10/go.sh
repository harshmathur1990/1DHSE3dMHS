#!/bin/bash
# go.sh: the MHS runs of the paper with B = 0 (3D hydrostatic equilibrium, no code change), hyades14, 8 ranks x 8 threads
# as on 26 Nov. Column HSE and truths are the paper's (linked); masks come from the real field (IO/tau252).
source ~/loadgcc.sh >/dev/null 2>&1
J=/tmp/julia-1.12.3/bin/julia
[ -x $J ] || { rsync -a /mn/stornext/astro/local/julia/julia-1.12.6/ /tmp/julia-1.12.6/; J=/tmp/julia-1.12.6/bin/julia; }
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
R=reports/hse3d_B0_2026-12-10
D=out/hse3d_B0_2026-12-10
P=out/paper_252_timing_2026-11-26
mkdir -p $D
/tmp/hsemhs_venv/bin/python $R/make_b0.py ../IO/tau252 ../IO/tau252_B0
for f in $P/colhse_*.h5 $P/colhse_*.log; do ln -sf $(realpath $f) $D/; done
MPIEXEC=$($J --startup-file=no --project=. -e 'using MPI; print(MPI.mpiexec().exec[1])')
for c in $R/configs/*.toml; do
  n=$(basename $c .toml)
  echo "host $(hostname) commit $(git rev-parse --short HEAD) julia $J ranks 8 threads 8 start $(date -Is)" > $D/$n.log
  /usr/bin/time -f "WALL %e s, maxrss/rank %M kB" $MPIEXEC -n 8 -genv NUMA_PER_NODE 8 test/scripts/numa_bind.sh \
    $J --startup-file=no --project=. -t 8 scripts/run.jl $c >> $D/$n.log 2>&1
  echo "EXIT $? end $(date -Is)" >> $D/$n.log
  echo "$n $(tail -1 $D/$n.log)"
done
# Cartesian force imbalance of the B = 0 state with the real field (and with B = 0)
$J --startup-file=no --project=. -t 64 scripts/ltaucut/force_diag.jl ../IO/tau252/input_eos_mu1.0.nc $D/mhs_eos_mu1.0.h5 \
  $D/diag_mhs_eos_mu1.0.h5 > $D/diag_mhs_eos_mu1.0.log 2>&1; echo "diag EXIT $?"
$J --startup-file=no --project=. -t 64 scripts/ltaucut/force_diag.jl ../IO/tau252_B0/input_eos_mu1.0.nc $D/mhs_eos_mu1.0.h5 \
  $D/diag_B0_mhs_eos_mu1.0.h5 > $D/diag_B0_mhs_eos_mu1.0.log 2>&1; echo "diag B0 EXIT $?"
echo ALLDONE
