#!/bin/bash
# launch.sh RANKS THREADS NAME ...: scripts/run.jl with NAME.toml, one rank per NUMA domain (numa_bind.sh), one after the other
source ~/loadgcc.sh >/dev/null 2>&1
rsync -a /mn/stornext/astro/local/julia/julia-1.12.3/ /tmp/julia-1.12.3/
J=/tmp/julia-1.12.3/bin/julia
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
D=out/review2_exp45_2026-11-27
R=$1; T=$2; shift 2
MPIEXEC=$($J --startup-file=no --project=. -e 'using MPI; print(MPI.mpiexec().exec[1])')
for n in "$@"; do
  echo "host $(hostname) commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src || echo +wt) ranks $R threads $T start $(date -Is)" > $D/$n.log
  /usr/bin/time -f "WALL %e s, maxrss/rank %M kB" $MPIEXEC -n $R -genv NUMA_PER_NODE $R test/scripts/numa_bind.sh \
    $J --startup-file=no --project=. -t $T scripts/run.jl $D/$n.toml >> $D/$n.log 2>&1
  echo "EXIT $? end $(date -Is)" >> $D/$n.log
done
