#!/bin/bash
# hyades6: the full regression suite, then the input rebuild
source ~/loadgcc.sh >/dev/null 2>&1
rsync -a /mn/stornext/astro/local/julia/julia-1.12.3/ /tmp/julia-1.12.3/
N=/mn/stornext/d9/data/harshm/HSEMHS/HSEMHS/out/paper_rerun_2026-11-27
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
echo "tests start $(date -Is)"
/usr/bin/time -f "WALL %e s" /tmp/julia-1.12.3/bin/julia --startup-file=no --project=. -t 4 test/runtests.jl > $N/tests.log 2>&1
echo "tests EXIT $? $(date -Is)"
bash $N/inputs/build.sh; echo "inputs done $(date -Is)"
echo ALLDONE
