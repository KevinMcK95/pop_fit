#!/bin/bash
# DR4 pass 0 (recipe A, --release dr4, approved cuts 2026-12-02).  usage: dr4_pass0.sh <target> <seed>
# Caches (*.csv.gz + logs) are copied from an earlier run of the same target if one exists (identical query).
set -euo pipefail
t=$1; seed=$2; W=~/home/pop_fit_work; P=~/home/envs/popfit/bin/python
export POPFIT_DATA=$W/popfit_data_dr3 GAIA_DR4_ROOT=~/gaia/dr4
D=$W/runs/dr4_${t}_s$seed; mkdir -p $D/gal_fitting_results/$t; cd $D
for src in $W/runs/dr4_${t}_s42 $W/runs/dr4_${t}_dry; do
  if [ "$src" != "$D" ] && ls $src/gal_fitting_results/$t/gaia_dr4_*.csv.gz >/dev/null 2>&1; then
    cp -n $src/gal_fitting_results/$t/gaia_dr4_*.csv.gz* $D/gal_fitting_results/$t/; echo "caches copied from $src" > cache_source.txt; break; fi; done
$P $W/local_dr3/timed.py $P $W/popfit/fit.py $t --release dr4 --dr4-cuts $W/dr4_prep_cca/quality_cuts/dr4_day1/APPROVED_dr4_cuts_1202.json \
  --exclude-nss --qso-correction --sampler nutpie --draws 1000 --tune 1000 --chains 4 --spatial-draws 1000 --spatial-tune 500 \
  --n-member-samples 1000 --fix-spatial free --seed $seed --qso-sys off --bright-frame-correction none --cstar-as-missing-colour \
  --mw-tail 1e-3 --perspective --qso-gaiaonly-budget --mw-flag-rate residual --bg-annulus-tail 10 > run.log 2>&1
tail -2 run.log
