#!/bin/bash
# all.sh: the generator jobs, then the solver jobs, 6 at a time
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS/out/control_2026-11-26
rsync -a /mn/stornext/astro/local/julia/julia-1.12.3/ /tmp/julia-1.12.3/
xargs -P 6 -L 1 ./gen1.sh < gen_jobs.txt
xargs -P 6 -L 1 ./run1.sh < run_jobs.txt
echo ALLDONE
