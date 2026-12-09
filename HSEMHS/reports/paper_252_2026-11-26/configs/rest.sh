#!/bin/bash
# rest.sh: the perturbation runs, the per-step history (measure_steps.jl) and the force diagnostics for the paper, after launch.sh
source ~/loadgcc.sh >/dev/null 2>&1
J=/tmp/julia-1.12.3/bin/julia
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
D=out/paper_252_timing_2026-11-26
P=""; for k in colhse mhs; do for t in small_s1 small_s2 small_s3 large_s1 large_s2 large_s3; do P="$P ${k}_pert_$t"; done; done
$D/launch.sh 8 8 $P
MPIEXEC=$($J --startup-file=no --project=. -e 'using MPI; print(MPI.mpiexec().exec[1])')
mkdir -p $D/ms_eos_mu1.0
echo "host $(hostname) commit $(git rev-parse --short HEAD) ranks 8 threads 8 start $(date -Is)" > $D/ms_eos_mu1.0.log
/usr/bin/time -f "WALL %e s, maxrss/rank %M kB" $MPIEXEC -n 8 -genv NUMA_PER_NODE 8 test/scripts/numa_bind.sh \
  $J --startup-file=no --project=. -t 8 scripts/viewing/measure_steps.jl ../IO/tau252/input_eos_mu1.0.nc $D/ms_eos_mu1.0 1.0 0.0 plane_parallel \
  stop=gn lm=gain forcing=ew precond=switch cg_cap=200 gn_tol=1e-3 max_steps=100 logtau_cut=-4 >> $D/ms_eos_mu1.0.log 2>&1
echo "EXIT $? end $(date -Is)" >> $D/ms_eos_mu1.0.log
diag() { $J --startup-file=no --project=. -t 64 scripts/ltaucut/force_diag.jl $1 $2 $3 > ${3%.h5}.log 2>&1; echo "$3 EXIT $?"; }
for s in colhse_eos_mu1.0 mhs_eos_mu1.0 cut6_eos_mu1.0 cutnone_eos_mu1.0; do diag ../IO/tau252/input_eos_mu1.0.nc $D/$s.h5 $D/diag_$s.h5; done
diag ../IO/tau252/input_eos_mu1.0.nc ../IO/tau252/truth_eos_mu1.0.h5 $D/diag_truth_eos_mu1.0.h5
for t in small_s1 small_s2 small_s3 large_s1 large_s2 large_s3; do for k in colhse mhs; do
  diag ../IO/tau252/perturbed/input_$t.nc $D/${k}_pert_$t.h5 $D/diag_${k}_pert_$t.h5; done; done
echo ALLDONE
