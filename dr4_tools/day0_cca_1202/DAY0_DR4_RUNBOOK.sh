#!/bin/bash
# DR4 day 0 (2026-12-02, 6am ET) runbook.  Run a step:  bash DAY0_DR4_RUNBOOK.sh <step>
# Steps are ordered; each is safe to rerun (builders resume; outputs are never overwritten silently).
# Everything is LOCAL (Flatiron mirror via pyarrow/DuckDB) -- no TAP.  1 CPU: run the long builders in background.
set -euo pipefail
W=~/home/pop_fit_work; S=~/home/systematics_work; R=$W/popfit
P=~/home/envs/popfit/bin/python
export POPFIT_DATA=$W/popfit_data_dr3
export GAIA_DR4_ROOT=${GAIA_DR4_ROOT:-~/gaia/dr4}
step=${1:-help}
case $step in
0|mount)      # is DR4 visible?  (the container bind-mounts each release; a server restart may be needed)
  ls $GAIA_DR4_ROOT | head -50; ls $GAIA_DR4_ROOT/*/ 2>/dev/null | head -80 ;;
1|schema)     # live schema vs our column maps + the draft data model -> DR4_SCHEMA_CHECK.md (exit 1 = fix maps first)
  mkdir -p $W/dr4_day0 && cd $W/dr4_day0 && $P $R/dr4_tools/dr4_schema_check.py --out DR4_SCHEMA_CHECK ;;
2|ids)        # gaia_crf4 in_crf4 id list for the high-purity QSO flag (--release dr4)
  $P $R/dr4_tools/build_crf4_ids.py ;;
3|qso-fast)   # DR4 quasar table, gaia_source route, random region order (background; partial combines possible)
  cd $S/crf4_local && nohup $P -I $W/local_dr3/timed.py $P -I -u build_crf4_dr4_local.py --out dr4 --fast > dr4_fast.log 2>&1 & ;;
3p|qso-partial) # combine the regions done so far (unbiased all-sky subsample) for a first look
  cd $S/crf4_local && $P -I build_crf4_dr4_local.py --out dr4 --fast --combine --partial ;;
4|maps)       # DR3 vs DR4 quasar maps by G (same quasars). Arg 2: DR4 table (partial or full)
  T=${2:?DR4 table parquet}; N=$(basename $T .parquet)
  cd $S/qso_maps && $P -I $W/local_dr3/timed.py $P -I qso_dr3_dr4_maps.py --dr3 ../crf3_local/crf3_dr3_local.parquet \
     --dr4 $T --out day1_$N ;;
5|local)      # small-scale V(theta) + GP zooms around Sculptor / NGC 300 / Leo I
  T=${2:?DR4 table parquet}; N=$(basename $T .parquet)
  cd $S/qso_local_field && $P -I $W/local_dr3/timed.py $P -I qso_local_field.py --dr3 ../crf3_local/crf3_dr3_local.parquet \
     --dr4 $T --out day1_$N ;;
6|cones)      # DR4 target cones (diagnostics + rejection-fraction distributions); fit-identical centres / radii
  for t in sculptor ngc_0300 leo_1; do $P $W/local_dr4/dr4_cone.py --target $t --out $W/cones_dr4/$t; done ;;
6m|match)     # §4.4: DR4 thresholds that reproduce the DR3 rejection fractions + distributions -> SHOW THE USER
  Q=$W/dr4_prep_cca/quality_cuts; O=$Q/dr4_day1
  for t in sculptor ngc_0300 leo_1; do
    $P $Q/dr4_threshold_match.py --dr3 $W/cones_dr3/$t.parquet --dr4 $W/cones_dr4/$t.parquet --name $t --out $O; done
  T=${2:-}; [ -n "$T" ] && $P $Q/dr4_threshold_match.py --dr3 $S/crf3_local/crf3_dr3_local.parquet --dr4 $T \
     --name quasars --quasars --out $O || true ;;
7|qso-full)   # full AGIS (all_source_astrometry) quasar table -- the reference build, after step 3 finishes
  cd $S/crf4_local && nohup $P -I $W/local_dr3/timed.py $P -I -u build_crf4_dr4_local.py --out dr4 > dr4_full.log 2>&1 & ;;
8|pass0)      # pass-0 fit (recipe A, --release dr4) ONLY after the user approves the --dr4-cuts JSON (HANDOFF §4.4)
  t=${2:?target}; seed=${3:-42}; C=${4:?approved dr4 cuts json}; D=$W/runs/dr4_${t}_s$seed; mkdir -p $D && cd $D
  $P $W/local_dr3/timed.py $P $R/fit.py $t --release dr4 --dr4-cuts $C --qso-correction --sampler nutpie --draws 1000 \
    --tune 1000 --chains 4 --spatial-draws 1000 --spatial-tune 500 --n-member-samples 1000 --fix-spatial free --seed $seed \
    --qso-sys off --bright-frame-correction none --cstar-as-missing-colour --mw-tail 1e-3 --perspective \
    --qso-gaiaonly-budget --mw-flag-rate residual --bg-annulus-tail 10 > run.log 2>&1 ;;
*) sed -n '2,6p' $0; grep -E '^[0-9a-z|-]+\)' $0 ;;
esac
