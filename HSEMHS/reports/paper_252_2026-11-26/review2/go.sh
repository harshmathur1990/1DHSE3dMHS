#!/bin/bash
# weights test (horiz_weight 0.1, 10 at mu = 1, cut -4) and force_diag with div B on truth, colhse, mhs and the two weighted runs
source ~/loadgcc.sh >/dev/null 2>&1
rsync -a /mn/stornext/astro/local/julia/julia-1.12.3/ /tmp/julia-1.12.3/
J=/tmp/julia-1.12.3/bin/julia
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
D=out/weights_2026-11-27; R=out/paper_252_timing_2026-11-26; I=../IO/tau252/input_eos_mu1.0.nc
MPIEXEC=$($J --startup-file=no --project=. -e 'using MPI; print(MPI.mpiexec().exec[1])')
for n in mhs_w0.1 mhs_w10; do
  echo "host $(hostname) commit $(git rev-parse --short HEAD)+horiz_weight ranks 8 threads 6 start $(date -Is)" > $D/$n.log
  /usr/bin/time -f "WALL %e s, maxrss/rank %M kB" $MPIEXEC -n 8 -genv NUMA_PER_NODE 8 test/scripts/numa_bind.sh \
    $J --startup-file=no --project=. -t 6 scripts/run.jl $D/$n.toml >> $D/$n.log 2>&1
  echo "EXIT $? end $(date -Is)" >> $D/$n.log
done
diag() { $J --startup-file=no --project=. -t 48 scripts/ltaucut/force_diag.jl $1 $2 $3 > ${3%.h5}.log 2>&1; echo "$3 EXIT $?"; }
diag $I ../IO/tau252/truth_eos_mu1.0.h5 $D/div_truth.h5
for s in colhse_eos_mu1.0 mhs_eos_mu1.0; do diag $I $R/$s.h5 $D/div_$s.h5; done
for s in mhs_w0.1 mhs_w10; do diag $I $D/$s.h5 $D/div_$s.h5; done
echo ALLDONE
