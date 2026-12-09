#!/bin/bash
source ~/loadgcc.sh >/dev/null 2>&1
rsync -a /mn/stornext/astro/local/julia/julia-1.12.3/ /tmp/julia-1.12.3/
J=/tmp/julia-1.12.3/bin/julia
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
D=out/fold_diag_2026-11-26
MPIEXEC=$($J --startup-file=no --project=. -e 'using MPI; print(MPI.mpiexec().exec[1])')
$MPIEXEC -n 8 -genv NUMA_PER_NODE 8 test/scripts/numa_bind.sh $J --startup-file=no --project=. -t 6 $D/diag.jl $D/cut5.toml > $D/diag.log 2>&1
echo "EXIT $?" >> $D/diag.log
