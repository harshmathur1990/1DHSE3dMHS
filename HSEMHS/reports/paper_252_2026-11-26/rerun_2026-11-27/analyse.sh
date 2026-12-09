#!/bin/bash
# the paper's analysis on the rerun (as for out/paper_252_timing_2026-11-26), then the comparison with the 26 Nov outputs
cd /mn/stornext/d9/data/harshm/HSEMHS/HSEMHS
R=reports/paper_252_2026-11-10; R2=reports/paper_252_2026-11-26; Q=out/paper_rerun_2026-11-27; N=$Q/main; W=$Q/weights
PY=/tmp/hsemhs_venv/bin/python; IO=../IO/tau252
$PY $R/metrics.py $N $IO > /dev/null 2>$N/err_metrics.txt
$PY $R/perturbed_metrics.py $N $IO > /dev/null 2>$N/err_pm.txt
for s in depression_sensitivity alignment_depth; do $PY $R/$s.py $N $IO > $N/$s.txt 2>&1; done
sed -e "s#^RD=.*#RD=\"$PWD/$N\"; IO=\"$PWD/../IO/tau252\"#" $R/perturbation_response.py > $N/perturbation_response_run.py
$PY $N/perturbation_response_run.py > $N/perturbation_response.txt 2>&1
$PY $R/step_history.py $IO/truth_eos_mu1.0.h5 $IO/input_eos_mu1.0.nc $N/ms_eos_mu1.0 > $N/step_history.txt 2>&1
mkdir -p $N/figs; $PY $R/make_figures.py $N $IO $N/figs > $N/make_figures.txt 2>&1
$PY $R2/mask_errors.py $N $IO > /dev/null 2>$N/err_mask.txt; cp $N/mask_errors.txt $W/mask_errors_table1.txt
$PY $R2/mask_errors.py $N $IO $PWD/$W/mhs_w0.1:eos_mu1.0:"μ=1 MHS w×0.1" $PWD/$W/mhs_w10:eos_mu1.0:"μ=1 MHS w×10" > /dev/null 2>>$N/err_mask.txt
mv $N/mask_errors.txt $W/mask_errors.txt
$PY $R2/div_summary.py $W/div_summary.txt truth:$W/div_truth.h5 colhse:$W/div_colhse_eos_mu1.0.h5 mhs:$W/div_mhs_eos_mu1.0.h5 \
   "mhs w×0.1:$W/div_mhs_w0.1.h5" "mhs w×10:$W/div_mhs_w10.h5" > /dev/null 2>$W/err_div.txt
C=$PWD/$Q/control; S=$PWD/scripts/viewing
(cd $C && $PY $S/control_summary.py > control_summary.txt 2>&1)
T=/tmp/hsemhs_ctl_rerun; rm -rf $T; mkdir -p $T/out; ln -s $C $T/out/control
(cd $T && for m in 1.0 0.3; do $PY $S/control_refine.py gs_mu$m gs_mu${m}_dz125 gs_mu${m}_dz62.5; done > $C/control_refine.txt 2>&1); rm -rf $T
$PY $Q/compare.py > $Q/compare.txt 2>&1
echo ANALYSED
