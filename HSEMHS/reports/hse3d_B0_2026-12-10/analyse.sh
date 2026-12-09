#!/bin/bash
# analyse.sh: the paper's metrics on the B = 0 runs (after go.sh), masks and truths from the real input (IO/tau252).
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
R=reports/hse3d_B0_2026-12-10
D=out/hse3d_B0_2026-12-10
P=$(realpath out/paper_252_timing_2026-11-26)
W=$(realpath out/weights_2026-11-27)
E=$(realpath out/review2_exp45_2026-11-27)
IO=../IO/tau252
PY=/tmp/hsemhs_venv/bin/python
S=reports/paper_252_2026-11-10
$PY $S/metrics.py $D $IO > /dev/null && cp $D/metrics.txt $R/metrics.txt
$PY $S/perturbed_metrics.py $D $IO > /dev/null && cp $D/perturbed_metrics.txt $R/
$PY $S/depression_sensitivity.py $D $IO > /dev/null && cp $D/depression_sensitivity.txt $R/
sed -e "s#^RD=.*#RD=\"$(realpath $D)\"; IO=\"$(realpath $IO)\"#" $S/perturbation_response.py > $R/perturbation_response_b0.py
$PY $R/perturbation_response_b0.py > $R/perturbation_response.txt
# z(τ=1) by mask, B = 0 runs next to the paper's MHS runs and the weight / cut-pressure tests
X=()
for c in eos_mu1.0 m3d_mu1.0 eos_mu0.707_az0 eos_mu0.5_az0; do X+=("$P/mhs_$c:$c:paper MHS (B) $c"); done
X+=("$P/mhspp_eos_mu0.5_az0:eos_mu0.5_az0:paper MHS (B) pp mu0.5")
for t in w0.1 w10; do X+=("mhs_$t:eos_mu1.0:B=0 horiz x${t#w}" "$W/mhs_$t:eos_mu1.0:paper horiz x${t#w}"); done
for t in m0.3 p0.3 m0.69 p0.69; do X+=("cutp_$t:eos_mu1.0:B=0 cutp $t" "$E/cutp_$t:eos_mu1.0:paper cutp $t"); done
$PY reports/paper_252_2026-11-26/mask_errors.py $D $IO "${X[@]}" > /dev/null
cp $D/mask_errors.txt $R/
echo ANALYSED
