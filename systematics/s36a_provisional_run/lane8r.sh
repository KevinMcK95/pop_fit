#!/bin/bash
# lane8r.sh (main 11-30): RESUME of the PROVISIONAL S36a shakedown fit (NOT the M0 law).  lane8 stopped at the 300-iteration cap on 11-29 04:48 (-ll -168316.92,
# |grad_z| 2.25, still decreasing ~0.05/iteration).  Same engine / inputs / cfg as lane8.sh, fit_s16.py --resume (theta checkpoint + saved preconditioner), 300 more
# iterations.  Iter-300 snapshot kept as fit_all/s36a_provisional_all_iter300_{theta.npy,result.json,log}.  Cores 0 (main) + 1-7,72-79; ALWAYS writes lanes8r.done.
D=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dev_1123/synth_1125/sys/real/s36a_provisional
cd $D
trap 'echo "LANES8R DONE $(TZ=America/New_York date "+%F %T %Z") rc=$rc" >> lanes8r.done' EXIT
rc=99
while [ $(awk '/^anon /{print $2}' /sys/fs/cgroup/system.slice/jupyter-kmckinnon.service/memory.stat) -gt 42949672960 ]; do sleep 60; done
echo "[$(TZ=America/New_York date '+%m-%d %H:%M:%S')] lane8r start s36a_provisional_all --resume" >> lane_8.log
JOINT_OUT=$D/fit_all/ JOINT_S16=$D/cfg_s36a_c2fi_sdisp.json JOINT_NDEV=1 JOINT_CPUS=1-7,72-79 PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 0 ~/.conda/envs/bp3m-test/bin/python -I -u run_s36a.py s36a_provisional_all 300 --resume > fit_all/s36a_provisional_all_resume1.log 2>&1
rc=$?
echo "[$(TZ=America/New_York date '+%m-%d %H:%M:%S')] lane8r end s36a_provisional_all rc=$rc" >> lane_8.log
exit $rc
