#!/bin/bash
# lane8h.sh (main 12-01): Laplace curvature (hess_s36a.py, unchanged) at the lane8r resume theta of the PROVISIONAL S36a shakedown (NOT the M0 law).
# Same env / cores as lane8r.sh (main core 0, workers 1-7,72-79). ALWAYS writes lanes8h.done.
D=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dev_1123/synth_1125/sys/real/s36a_provisional
cd $D
trap 'echo "LANES8H DONE $(TZ=America/New_York date "+%F %T %Z") rc=$rc" >> lanes8h.done' EXIT
rc=99
while [ $(awk '/^anon /{print $2}' /sys/fs/cgroup/system.slice/jupyter-kmckinnon.service/memory.stat) -gt 42949672960 ]; do sleep 60; done
echo "[$(TZ=America/New_York date '+%m-%d %H:%M:%S')] lane8h start hess s36a_provisional_all" >> lane_8.log
JOINT_OUT=$D/fit_all/ JOINT_S16=$D/cfg_s36a_c2fi_sdisp.json JOINT_NDEV=1 JOINT_CPUS=1-7,72-79 PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 0 ~/.conda/envs/bp3m-test/bin/python -I -u hess_s36a.py s36a_provisional_all > fit_all/s36a_provisional_all_hess.log 2>&1
rc=$?
echo "[$(TZ=America/New_York date '+%m-%d %H:%M:%S')] lane8h end hess rc=$rc" >> lane_8.log
exit $rc
