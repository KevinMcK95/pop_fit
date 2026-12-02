#!/bin/bash
# lane8.sh: PROVISIONAL S36a shakedown real systematics fit (user-approved 11-28; NOT the M0 law): engine src_s36c6_ullog (unchanged fit_s16.py via run_s36a.py), c2_fi + sint_prior (sdisp_prior_v3),
# memberships sysprep build/cur2 (P0 >= 0.5, P >= 1e-6), full CRF3 quasars, PROD-CAND knots, v1.1 start.  Main on CPU 0, 15 sharded workers on 1-7,72-79.  anon < 40 GiB before the start;
# ALWAYS writes lanes8.done (rc) at exit.
D=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dev_1123/synth_1125/sys/real/s36a_provisional
cd $D
trap 'echo "LANES8 DONE $(TZ=America/New_York date "+%F %T %Z") rc=$rc" >> lanes8.done' EXIT
rc=99
while [ $(awk '/^anon /{print $2}' /sys/fs/cgroup/system.slice/jupyter-kmckinnon.service/memory.stat) -gt 42949672960 ]; do sleep 60; done
echo "[$(TZ=America/New_York date '+%m-%d %H:%M:%S')] lane8 start s36a_provisional_all" >> lane_8.log
JOINT_OUT=$D/fit_all/ JOINT_S16=$D/cfg_s36a_c2fi_sdisp.json JOINT_NDEV=1 JOINT_CPUS=1-7,72-79 PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 0 ~/.conda/envs/bp3m-test/bin/python -I -u run_s36a.py s36a_provisional_all 300 > fit_all/s36a_provisional_all.log 2>&1
rc=$?
echo "[$(TZ=America/New_York date '+%m-%d %H:%M:%S')] lane8 end s36a_provisional_all rc=$rc" >> lane_8.log
exit $rc
