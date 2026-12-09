#!/bin/bash
# hyades14: Table 1 cases, the perturbed runs + history + force diagnostics, the weighted runs + ∇·B, Appendix A
N=/mn/stornext/d9/data/harshm/HSEMHS/HSEMHS/out/paper_rerun_2026-11-27
echo "start $(date -Is)"
$N/main/launch.sh 8 8 $(cat $N/main/cases.txt); echo "table1 done $(date -Is)"
$N/main/rest.sh; echo "rest done $(date -Is)"
$N/weights/go.sh; echo "weights done $(date -Is)"
$N/control/all.sh; echo "control done $(date -Is)"
echo ALLDONE
